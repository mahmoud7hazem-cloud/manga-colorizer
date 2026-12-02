from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent
REPO_DIR = ROOT_DIR / "manga-colorization-v2"
MODELS_DIR = ROOT_DIR / "models"
GENERATOR_PT = REPO_DIR / "networks" / "generator.zip"
DENOISER_PT = REPO_DIR / "denoising" / "models" / "net_rgb.pth"
GENERATOR_ONNX = MODELS_DIR / "generator.onnx"
DENOISER_ONNX = MODELS_DIR / "denoiser.onnx"


class ExportableGenerator(nn.Module):
    """Wraps Colorizer to return only the RGB colorized tensor."""

    def __init__(self, colorizer: nn.Module) -> None:
        super().__init__()
        self.colorizer = colorizer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fake, _ = self.colorizer(x)
        return fake


class ExportableFFDNet(nn.Module):
    """ONNX-friendly FFDNet denoiser replacing custom Variable/autograd ops."""

    def __init__(self, dncnn: nn.Module) -> None:
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(2)
        self.dncnn = dncnn
        self.shuffle = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        down = self.unshuffle(x)
        noise_map = sigma.view(1, 1, 1, 1).expand(1, 3, down.shape[2], down.shape[3])
        feat = torch.cat((noise_map, down), dim=1)
        pred_noise = self.shuffle(self.dncnn(feat))
        return torch.clamp(x - pred_noise, 0.0, 1.0)


def export_models() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    repo_str = str(REPO_DIR)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    prev_cwd = os.getcwd()
    try:
        os.chdir(REPO_DIR)
        from colorizator import MangaColorizator
        from denoising.denoiser import FFDNetDenoiser
        from denoising.models import FFDNet
        from denoising.utils import remove_dataparallel_wrapper
        from networks.models import Colorizer

        # 1. Export Generator
        print("Exporting generator to ONNX...", flush=True)
        colorizer = Colorizer().eval()
        colorizer.generator.load_state_dict(torch.load(str(GENERATOR_PT), map_location="cpu"))
        gen_wrap = ExportableGenerator(colorizer).eval()
        dummy_gen = torch.zeros(1, 5, 576, 576, dtype=torch.float32)

        with torch.no_grad():
            torch.onnx.export(
                gen_wrap,
                (dummy_gen,),
                str(GENERATOR_ONNX),
                dynamo=False,
                external_data=False,
                opset_version=17,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={
                    "input": {2: "height", 3: "width"},
                    "output": {2: "height", 3: "width"},
                },
            )
        onnx.checker.check_model(str(GENERATOR_ONNX))
        print(
            f"Saved {GENERATOR_ONNX.name} ({GENERATOR_ONNX.stat().st_size / 1024**2:.2f} MB)",
            flush=True,
        )

        # 2. Export FFDNet Denoiser
        print("Exporting denoiser to ONNX...", flush=True)
        ffdnet = FFDNet(num_input_channels=3)
        state_dict = torch.load(str(DENOISER_PT), map_location="cpu")
        state_dict = remove_dataparallel_wrapper(state_dict)
        ffdnet.load_state_dict(state_dict)
        ffdnet.eval()
        den_wrap = ExportableFFDNet(ffdnet.intermediate_dncnn).eval()

        dummy_img = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
        dummy_sigma = torch.tensor([25.0 / 255.0], dtype=torch.float32)

        with torch.no_grad():
            torch.onnx.export(
                den_wrap,
                (dummy_img, dummy_sigma),
                str(DENOISER_ONNX),
                dynamo=False,
                external_data=False,
                opset_version=17,
                do_constant_folding=True,
                input_names=["image", "sigma"],
                output_names=["denoised"],
                dynamic_axes={
                    "image": {2: "height", 3: "width"},
                    "denoised": {2: "height", 3: "width"},
                },
            )
        onnx.checker.check_model(str(DENOISER_ONNX))
        print(
            f"Saved {DENOISER_ONNX.name} ({DENOISER_ONNX.stat().st_size / 1024**2:.2f} MB)",
            flush=True,
        )

        # 3. Verify tensor-level parity against PyTorch
        print("Verifying ONNX numerical parity...", flush=True)
        pt_denoiser = FFDNetDenoiser("cpu")
        sample_path = ROOT_DIR / "pages_test" / "page_0001.png"
        if not sample_path.is_file():
            raise FileNotFoundError(f"Expected sample page for verification: {sample_path}")

        with Image.open(sample_path) as im:
            rgb_u8 = np.asarray(im.convert("RGB"), dtype=np.uint8)

        # Compare FFDNet denoiser output on same resized tensor
        pt_den_u8 = pt_denoiser.get_denoised_image(rgb_u8, sigma=25)
        small = np.asarray(
            Image.fromarray(rgb_u8).resize((256, 384), Image.Resampling.BOX),
            dtype=np.float32,
        ) / 255.0
        nchw = np.transpose(small, (2, 0, 1))[None, ...]
        sigma_arr = np.array([25.0 / 255.0], dtype=np.float32)

        with torch.no_grad():
            pt_den_t = pt_denoiser.model(torch.from_numpy(nchw), torch.from_numpy(sigma_arr))
            pt_den_clean = torch.clamp(torch.from_numpy(nchw) - pt_den_t, 0.0, 1.0).numpy()

        den_sess = ort.InferenceSession(str(DENOISER_ONNX), providers=["CPUExecutionProvider"])
        ort_den_clean = den_sess.run(None, {"image": nchw, "sigma": sigma_arr})[0]
        den_diff = float(np.max(np.abs(pt_den_clean - ort_den_clean)))
        print(f"Denoiser max abs diff: {den_diff:.6f}", flush=True)
        assert den_diff < 1e-4, f"Denoiser parity failed: {den_diff}"

        # Compare Generator output on identical [1, 5, H, W] input tensor
        pt_colorizer = MangaColorizator(
            "cpu", generator_path=str(GENERATOR_PT), extractor_path=str(REPO_DIR / "networks" / "extractor.pth")
        )
        pt_colorizer.set_image(rgb_u8, size=576, apply_denoise=True, denoise_sigma=25)
        inp_tensor = torch.cat([pt_colorizer.current_image, pt_colorizer.current_hint], 1).numpy()
        with torch.no_grad():
            pt_gen_out = pt_colorizer.colorizer(torch.from_numpy(inp_tensor))[0].numpy()

        gen_sess = ort.InferenceSession(str(GENERATOR_ONNX), providers=["CPUExecutionProvider"])
        ort_gen_out = gen_sess.run(None, {"input": inp_tensor})[0]
        gen_diff = float(np.max(np.abs(pt_gen_out - ort_gen_out)))
        print(f"Generator max abs diff: {gen_diff:.6f}", flush=True)
        assert gen_diff < 1e-4, f"Generator parity failed: {gen_diff}"
        assert pt_den_u8.shape[2] == 3

        print("ONNX EXPORT AND PARITY VERIFIED", flush=True)
    finally:
        os.chdir(prev_cwd)


if __name__ == "__main__":
    export_models()
