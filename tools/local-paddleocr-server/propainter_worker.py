#!/usr/bin/env python3
"""Long-lived ProPainter worker used by remove_chinese_text.py."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback
from pathlib import Path


PROTOCOL_PREFIX = "@@OPENREEL_PROPAINTER@@"


def emit(payload: dict) -> None:
    print(PROTOCOL_PREFIX + json.dumps(payload, ensure_ascii=True), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fp16", action="store_true")
    return parser.parse_args()


class ProPainterEngine:
    def __init__(self, root: Path, device_name: str, fp16: bool) -> None:
        root = root.resolve()
        sys.path.insert(0, str(root))
        os.chdir(root)

        import cv2
        import numpy as np
        import torch
        from core.utils import to_tensors
        from inference_propainter import (
            get_ref_index,
            pretrain_model_url,
            read_frame_from_videos,
            read_mask,
            resize_frames,
        )
        from model.modules.flow_comp_raft import RAFT_bi
        from model.propainter import InpaintGenerator
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet
        from utils.download_util import load_file_from_url

        self.cv2 = cv2
        self.np = np
        self.torch = torch
        self.to_tensors = to_tensors
        self.get_ref_index = get_ref_index
        self.read_frame_from_videos = read_frame_from_videos
        self.read_mask = read_mask
        self.resize_frames = resize_frames
        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable in the ProPainter environment")
        self.use_half = bool(fp16 and self.device.type == "cuda")

        weights = root / "weights"
        raft_path = load_file_from_url(
            url=os.path.join(pretrain_model_url, "raft-things.pth"),
            model_dir=str(weights),
            progress=True,
            file_name=None,
        )
        self.fix_raft = RAFT_bi(raft_path, self.device)

        flow_path = load_file_from_url(
            url=os.path.join(pretrain_model_url, "recurrent_flow_completion.pth"),
            model_dir=str(weights),
            progress=True,
            file_name=None,
        )
        self.fix_flow_complete = RecurrentFlowCompleteNet(flow_path)
        for parameter in self.fix_flow_complete.parameters():
            parameter.requires_grad = False
        self.fix_flow_complete.to(self.device).eval()

        model_path = load_file_from_url(
            url=os.path.join(pretrain_model_url, "ProPainter.pth"),
            model_dir=str(weights),
            progress=True,
            file_name=None,
        )
        self.model = InpaintGenerator(model_path=model_path).to(self.device).eval()
        if self.use_half:
            self.fix_flow_complete.half()
            self.model.half()

    def stage(self, job_id: int, name: str, current: int = 0, total: int = 0) -> None:
        emit({"event": "stage", "job_id": job_id, "stage": name, "current": current, "total": total})

    def process(self, request: dict) -> None:
        cv2 = self.cv2
        np = self.np
        torch = self.torch
        job_id = int(request["job_id"])
        frame_dir = str(request["frame_dir"])
        mask_dir = str(request["mask_dir"])
        result_dir = Path(request["result_dir"])
        width = int(request["width"])
        height = int(request["height"])
        neighbor_length = max(2, int(request["neighbor_length"]))
        ref_stride = max(1, int(request["ref_stride"]))
        subvideo_length = max(1, int(request["subvideo_length"]))
        raft_iter = max(1, int(request.get("raft_iter", 20)))

        self.stage(job_id, "read")
        frames, _, _, _ = self.read_frame_from_videos(frame_dir)
        if not frames:
            raise RuntimeError("ProPainter job contains no frames")
        frames, size, out_size = self.resize_frames(frames, (width, height))
        flow_masks, masks_dilated = self.read_mask(
            mask_dir,
            len(frames),
            size,
            flow_mask_dilates=0,
            mask_dilates=0,
        )
        frame_arrays = [np.array(frame).astype(np.uint8) for frame in frames]
        frame_tensor = self.to_tensors()(frames).unsqueeze(0) * 2 - 1
        flow_mask_tensor = self.to_tensors()(flow_masks).unsqueeze(0)
        mask_tensor = self.to_tensors()(masks_dilated).unsqueeze(0)
        frame_tensor = frame_tensor.to(self.device)
        flow_mask_tensor = flow_mask_tensor.to(self.device)
        mask_tensor = mask_tensor.to(self.device)
        video_length = frame_tensor.size(1)

        self.stage(job_id, "flow")
        with torch.no_grad():
            short_clip_len = 12 if frame_tensor.size(-1) <= 640 else 8
            if frame_tensor.size(-1) > 720:
                short_clip_len = 4 if frame_tensor.size(-1) <= 1280 else 2
            if video_length > short_clip_len:
                forward_parts = []
                backward_parts = []
                for start in range(0, video_length, short_clip_len):
                    end = min(video_length, start + short_clip_len)
                    clip = frame_tensor[:, start:end] if start == 0 else frame_tensor[:, start - 1 : end]
                    flow_forward, flow_backward = self.fix_raft(clip, iters=raft_iter)
                    forward_parts.append(flow_forward)
                    backward_parts.append(flow_backward)
                flows = (torch.cat(forward_parts, dim=1), torch.cat(backward_parts, dim=1))
            else:
                flows = self.fix_raft(frame_tensor, iters=raft_iter)

            if self.use_half:
                frame_tensor = frame_tensor.half()
                flow_mask_tensor = flow_mask_tensor.half()
                mask_tensor = mask_tensor.half()
                flows = (flows[0].half(), flows[1].half())

            self.stage(job_id, "complete-flow")
            flow_length = flows[0].size(1)
            if flow_length > subvideo_length:
                completed_forward = []
                completed_backward = []
                pad_length = 5
                for start in range(0, flow_length, subvideo_length):
                    slice_start = max(0, start - pad_length)
                    slice_end = min(flow_length, start + subvideo_length + pad_length)
                    trim_start = start - slice_start
                    trim_end = slice_end - min(flow_length, start + subvideo_length)
                    completed, _ = self.fix_flow_complete.forward_bidirect_flow(
                        (flows[0][:, slice_start:slice_end], flows[1][:, slice_start:slice_end]),
                        flow_mask_tensor[:, slice_start : slice_end + 1],
                    )
                    completed = self.fix_flow_complete.combine_flow(
                        (flows[0][:, slice_start:slice_end], flows[1][:, slice_start:slice_end]),
                        completed,
                        flow_mask_tensor[:, slice_start : slice_end + 1],
                    )
                    end_index = slice_end - slice_start - trim_end
                    completed_forward.append(completed[0][:, trim_start:end_index])
                    completed_backward.append(completed[1][:, trim_start:end_index])
                predicted_flows = (torch.cat(completed_forward, dim=1), torch.cat(completed_backward, dim=1))
            else:
                predicted_flows, _ = self.fix_flow_complete.forward_bidirect_flow(flows, flow_mask_tensor)
                predicted_flows = self.fix_flow_complete.combine_flow(
                    flows,
                    predicted_flows,
                    flow_mask_tensor,
                )

            self.stage(job_id, "propagate")
            masked_frames = frame_tensor * (1 - mask_tensor)
            image_subvideo_length = min(100, subvideo_length)
            if video_length > image_subvideo_length:
                updated_frame_parts = []
                updated_mask_parts = []
                pad_length = 10
                for start in range(0, video_length, image_subvideo_length):
                    slice_start = max(0, start - pad_length)
                    slice_end = min(video_length, start + image_subvideo_length + pad_length)
                    trim_start = start - slice_start
                    trim_end = slice_end - min(video_length, start + image_subvideo_length)
                    batch, length, _, model_height, model_width = mask_tensor[:, slice_start:slice_end].size()
                    flow_slice = (
                        predicted_flows[0][:, slice_start : slice_end - 1],
                        predicted_flows[1][:, slice_start : slice_end - 1],
                    )
                    propagated, propagated_masks = self.model.img_propagation(
                        masked_frames[:, slice_start:slice_end],
                        flow_slice,
                        mask_tensor[:, slice_start:slice_end],
                        "nearest",
                    )
                    updated = frame_tensor[:, slice_start:slice_end] * (1 - mask_tensor[:, slice_start:slice_end])
                    updated += propagated.view(batch, length, 3, model_height, model_width) * mask_tensor[:, slice_start:slice_end]
                    updated_masks = propagated_masks.view(batch, length, 1, model_height, model_width)
                    end_index = slice_end - slice_start - trim_end
                    updated_frame_parts.append(updated[:, trim_start:end_index])
                    updated_mask_parts.append(updated_masks[:, trim_start:end_index])
                updated_frames = torch.cat(updated_frame_parts, dim=1)
                updated_masks = torch.cat(updated_mask_parts, dim=1)
            else:
                batch, length, _, model_height, model_width = mask_tensor.size()
                propagated, propagated_masks = self.model.img_propagation(
                    masked_frames,
                    predicted_flows,
                    mask_tensor,
                    "nearest",
                )
                updated_frames = frame_tensor * (1 - mask_tensor)
                updated_frames += propagated.view(batch, length, 3, model_height, model_width) * mask_tensor
                updated_masks = propagated_masks.view(batch, length, 1, model_height, model_width)

            self.stage(job_id, "inpaint")
            completed_frames = [None] * video_length
            neighbor_stride = max(1, neighbor_length // 2)
            ref_count = subvideo_length // ref_stride if video_length > subvideo_length else -1
            steps = list(range(0, video_length, neighbor_stride))
            for step_index, midpoint in enumerate(steps, start=1):
                neighbor_ids = list(
                    range(
                        max(0, midpoint - neighbor_stride),
                        min(video_length, midpoint + neighbor_stride + 1),
                    )
                )
                reference_ids = self.get_ref_index(
                    midpoint,
                    neighbor_ids,
                    video_length,
                    ref_stride,
                    ref_count,
                )
                selected_ids = neighbor_ids + reference_ids
                predicted = self.model(
                    updated_frames[:, selected_ids],
                    (
                        predicted_flows[0][:, neighbor_ids[:-1]],
                        predicted_flows[1][:, neighbor_ids[:-1]],
                    ),
                    mask_tensor[:, selected_ids],
                    updated_masks[:, selected_ids],
                    len(neighbor_ids),
                )
                predicted = ((predicted.view(-1, 3, model_height, model_width) + 1) / 2)
                predicted = predicted.cpu().permute(0, 2, 3, 1).numpy() * 255
                binary_masks = mask_tensor[0, neighbor_ids].cpu().permute(0, 2, 3, 1).numpy().astype(np.uint8)
                for index, frame_index in enumerate(neighbor_ids):
                    image = np.array(predicted[index]).astype(np.uint8) * binary_masks[index]
                    image += frame_arrays[frame_index] * (1 - binary_masks[index])
                    if completed_frames[frame_index] is None:
                        completed_frames[frame_index] = image
                    else:
                        completed_frames[frame_index] = (
                            completed_frames[frame_index].astype(np.float32) * 0.5
                            + image.astype(np.float32) * 0.5
                        ).astype(np.uint8)
                if step_index == 1 or step_index == len(steps) or step_index % 10 == 0:
                    self.stage(job_id, "inpaint", step_index, len(steps))

        self.stage(job_id, "write")
        result_dir.mkdir(parents=True, exist_ok=True)
        for index, frame in enumerate(completed_frames):
            if frame is None:
                raise RuntimeError(f"ProPainter did not produce frame {index}")
            frame = cv2.resize(frame, out_size, interpolation=cv2.INTER_CUBIC)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(result_dir / f"{index:08d}.png"), frame):
                raise RuntimeError(f"Cannot write ProPainter result frame {index}")

    def cleanup(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()


def main() -> int:
    args = parse_args()
    try:
        engine = ProPainterEngine(args.root, args.device, args.fp16)
    except BaseException as error:
        emit({"event": "fatal", "error": str(error), "traceback": traceback.format_exc()})
        return 2
    emit({"event": "ready", "device": str(engine.device), "fp16": engine.use_half})
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except json.JSONDecodeError as error:
            emit({"event": "error", "job_id": None, "error": f"Invalid request JSON: {error}"})
            continue
        if request.get("command") == "shutdown":
            emit({"event": "stopped"})
            return 0
        job_id = request.get("job_id")
        try:
            engine.process(request)
            emit({"event": "complete", "job_id": job_id})
        except BaseException as error:
            message = str(error)
            lowered = message.lower()
            emit(
                {
                    "event": "error",
                    "job_id": job_id,
                    "error": message,
                    "out_of_memory": (
                        "out of memory" in lowered
                        or "cuda error: memory" in lowered
                        or "cudnn_status_alloc_failed" in lowered
                    ),
                    "traceback": traceback.format_exc(),
                }
            )
        finally:
            engine.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
