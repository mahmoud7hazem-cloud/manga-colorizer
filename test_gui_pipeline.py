from __future__ import annotations

import http.cookiejar
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image

from colorize_pipeline import (
    ONNX_DENOISER_PATH,
    ONNX_GENERATOR_PATH,
    ROOT_DIR,
    ColorizeConfig,
    ColorizerEngine,
    default_output_path,
    detect_device_info,
    infer_input_mode,
    inspect_input,
    is_complete_cbz,
    is_complete_output,
    is_complete_pdf,
    list_folder_images,
    parse_page_range,
    quick_inspect_input,
)
from manga_colorizer_gui import AppController, MangaHTTPServer


def assert_raises(exc_type: type[Exception], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} for {fn.__name__}{args}")


def _make_pdf_from_images(pdf_path: Path, image_paths: list[Path]) -> None:
    with pymupdf.open() as doc:
        for src in image_paths:
            with Image.open(src) as im:
                w, h = im.size
            pg = doc.new_page(width=w, height=h)
            pg.insert_image(pg.rect, filename=str(src))
        doc.save(str(pdf_path))


def test_fast_startup() -> None:
    code = (
        "import sys, time; "
        "t = time.perf_counter(); "
        "import manga_colorizer_gui; "
        "dt = time.perf_counter() - t; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported!'; "
        "assert 'pymupdf' not in sys.modules, 'pymupdf eagerly imported!'; "
        "assert dt < 1.0, f'slow import: {dt:.2f}s'; "
        "print(f'fast import OK: {dt:.3f}s')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "fast import OK" in proc.stdout, proc.stdout


def test_unit_helpers() -> None:
    assert parse_page_range("", 5) == [0, 1, 2, 3, 4]
    assert parse_page_range("2", 5) == [1]
    assert parse_page_range("1-3", 5) == [0, 1, 2]
    assert parse_page_range("5, 1-2, 2", 5) == [0, 1, 4]

    assert_raises(ValueError, parse_page_range, "0", 5)
    assert_raises(ValueError, parse_page_range, "6", 5)
    assert_raises(ValueError, parse_page_range, "4-2", 5)
    assert_raises(ValueError, parse_page_range, "abc", 5)
    assert_raises(ValueError, parse_page_range, "1-", 5)

    assert default_output_path(Path("a/vol1.pdf"), "pdf") == Path("a/vol1_colored.pdf")
    assert default_output_path(Path("a/vol1.pdf"), "pdf", "cbz") == Path("a/vol1_colored.cbz")
    assert default_output_path(Path("a/vol1.cbz"), "cbz") == Path("a/vol1_colored.cbz")
    assert default_output_path(Path("a/vol1.cbz"), "cbz", "pdf") == Path("a/vol1_colored.pdf")
    assert default_output_path(Path("a/p1.jpg"), "image") == Path("a/p1_colorized.png")
    assert default_output_path(Path("a/pages"), "folder") == Path("a/pages/colorization")

    assert infer_input_mode(Path("a/vol1.PDF")) == "pdf"
    assert infer_input_mode(Path("a/ch1.EPUB")) == "pdf"
    assert infer_input_mode(Path("a/vol1.cbz")) == "cbz"
    assert infer_input_mode(Path("a/vol1.CBR")) == "cbz"
    assert infer_input_mode(Path("a/vol1.cb7")) == "cbz"
    assert infer_input_mode(Path("a/vol1.cbt")) == "cbz"
    assert infer_input_mode(Path("a/vol1.zip")) == "cbz"
    assert infer_input_mode(Path("a/page1.png")) == "image"
    assert infer_input_mode(Path("a/page1.webp")) == "image"
    assert infer_input_mode(Path("a/page1.avif")) == "image"
    assert infer_input_mode(Path("a/page1.tiff")) == "image"

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for name in ("page_10.png", "page_2.png", "page_1.jpg", "notes.txt"):
            (tmp / name).write_bytes(b"x")
        found = [p.name for p in list_folder_images(tmp)]
        assert found == ["page_1.jpg", "page_2.png", "page_10.png"], found
        assert infer_input_mode(tmp) == "folder"
        assert quick_inspect_input(tmp, "folder") == "3 images"

        sample_img = ROOT_DIR / "pages_test" / "page_0001.png"
        in_pdf = tmp / "in.pdf"
        out_pdf = tmp / "out.pdf"
        _make_pdf_from_images(in_pdf, [sample_img, sample_img])
        _make_pdf_from_images(out_pdf, [sample_img, sample_img])
        assert quick_inspect_input(in_pdf, "pdf") == "2 pages"
        assert is_complete_pdf(out_pdf, 2)
        assert not is_complete_pdf(out_pdf, 3)

        pdf_cfg = ColorizeConfig(input_path=in_pdf, input_mode="pdf", output_path=out_pdf)
        assert is_complete_output(pdf_cfg)[0]

        wrong_cfg = ColorizeConfig(
            input_path=in_pdf, input_mode="pdf", output_path=out_pdf, page_range="1"
        )
        assert not is_complete_output(wrong_cfg)[0]

        corrupt_pdf = tmp / "corrupt.pdf"
        corrupt_pdf.write_bytes(b"not a real pdf")
        assert not is_complete_pdf(corrupt_pdf, 2)
        assert not is_complete_output(
            ColorizeConfig(input_path=in_pdf, input_mode="pdf", output_path=corrupt_pdf)
        )[0]

        out_img = tmp / "done.png"
        shutil.copy2(sample_img, out_img)
        assert "×" in quick_inspect_input(out_img, "image")
        assert is_complete_output(
            ColorizeConfig(input_path=sample_img, input_mode="image", output_path=out_img)
        )[0]

        in_cbz = tmp / "in.cbz"
        out_cbz = tmp / "out.cbz"
        with zipfile.ZipFile(in_cbz, "w") as zf:
            zf.write(sample_img, arcname="ch1/page_01.png")
            zf.write(sample_img, arcname="ch1/page_02.png")
            zf.writestr("__MACOSX/._junk.png", b"macjunk")
        shutil.copy2(in_cbz, out_cbz)
        assert quick_inspect_input(in_cbz, "cbz") == "2 pages"
        assert is_complete_cbz(out_cbz, 2)
        assert not is_complete_cbz(out_cbz, 3)
        assert is_complete_output(
            ColorizeConfig(input_path=in_cbz, input_mode="cbz", output_path=out_cbz)
        )[0]
        assert not is_complete_output(
            ColorizeConfig(input_path=in_cbz, input_mode="cbz", output_path=out_cbz, page_range="1")
        )[0]


def test_end_to_end_pipeline() -> None:
    sample_dir = ROOT_DIR / "pages_test"
    p1 = sample_dir / "page_0001.png"
    p2 = sample_dir / "page_0002.png"
    assert p1.is_file() and p2.is_file(), "Expected sample pages in pages_test/"

    has_cuda, dev_name = detect_device_info()
    device = "cuda" if has_cuda else "cpu"
    print(f"Running pipeline tests on {device} ({dev_name})...")

    engine = ColorizerEngine()

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # Same-path overwrite guard
        assert_raises(
            ValueError,
            engine.run_job,
            ColorizeConfig(
                input_path=p1,
                input_mode="image",
                output_path=p1,
                device=device,
            ),
            threading.Event(),
            lambda _e: None,
        )

        # 1. Image mode
        img_out = tmp / "out_page1.png"
        events: list[dict] = []
        res = engine.run_job(
            ColorizeConfig(
                input_path=p1,
                input_mode="image",
                output_path=img_out,
                device=device,
                size=576,
                denoise=True,
                denoise_sigma=25,
            ),
            threading.Event(),
            events.append,
        )
        assert res == img_out and img_out.is_file()
        with Image.open(img_out) as im:
            assert im.mode == "RGB"
            arr = np.asarray(im, dtype=np.int16)
            chroma_diff = np.abs(arr[:, :, 0] - arr[:, :, 2]).mean()
            assert chroma_diff > 1.0, f"Output appears grayscale (chroma_diff={chroma_diff})"
        assert any(e["type"] == "done" for e in events)

        # 2. PDF mode + cancellation check
        in_pdf = tmp / "sample.pdf"
        _make_pdf_from_images(in_pdf, [p1, p2])

        cancelled_out = tmp / "cancelled.pdf"
        cancel_ev = threading.Event()
        cancel_ev.set()
        cancel_events: list[dict] = []
        res_cancel = engine.run_job(
            ColorizeConfig(
                input_path=in_pdf,
                input_mode="pdf",
                output_path=cancelled_out,
                device=device,
                dpi=120,
            ),
            cancel_ev,
            cancel_events.append,
        )
        assert res_cancel is None
        assert not cancelled_out.exists()
        assert not cancelled_out.with_name("cancelled.tmp.pdf").exists()
        assert any(e["type"] == "cancelled" for e in cancel_events)

        pdf_out = tmp / "colored.pdf"
        res_pdf = engine.run_job(
            ColorizeConfig(
                input_path=in_pdf,
                input_mode="pdf",
                output_path=pdf_out,
                device=device,
                size=576,
                dpi=120,
                page_range="1-2",
            ),
            threading.Event(),
            lambda _e: None,
        )
        assert res_pdf == pdf_out and pdf_out.is_file()
        with pymupdf.open(str(pdf_out)) as out_doc:
            assert len(out_doc) == 2

        # 3. Folder mode + stitch PDF
        in_folder = tmp / "folder_in"
        in_folder.mkdir()
        shutil.copy2(p1, in_folder / "page_01.png")
        shutil.copy2(p2, in_folder / "page_02.png")
        out_folder = tmp / "folder_out"
        res_folder = engine.run_job(
            ColorizeConfig(
                input_path=in_folder,
                input_mode="folder",
                output_path=out_folder,
                device=device,
                size=576,
                stitch_folder_pdf=True,
            ),
            threading.Event(),
            lambda _e: None,
        )
        assert res_folder == out_folder
        assert (out_folder / "page_01.png").is_file()
        assert (out_folder / "page_02.png").is_file()
        stitched = out_folder / "folder_in_colored.pdf"
        assert stitched.is_file()
        with pymupdf.open(str(stitched)) as s_doc:
            assert len(s_doc) == 2

        # 4. Batch mode + resumable skip + partial resume
        batch_pdf1 = tmp / "vol_1.pdf"
        batch_pdf2 = tmp / "vol_2.pdf"
        _make_pdf_from_images(batch_pdf1, [p1])
        _make_pdf_from_images(batch_pdf2, [p1, p2])
        batch_out1 = tmp / "vol_1_colored.pdf"
        batch_out2 = tmp / "vol_2_colored.pdf"
        batch_cfgs = [
            ColorizeConfig(
                input_path=batch_pdf1,
                input_mode="pdf",
                output_path=batch_out1,
                device="auto",
                size=576,
                dpi=120,
            ),
            ColorizeConfig(
                input_path=batch_pdf2,
                input_mode="pdf",
                output_path=batch_out2,
                device="auto",
                size=576,
                dpi=120,
            ),
        ]

        summary1 = engine.run_batch(batch_cfgs, threading.Event(), lambda _e: None, skip_completed=True)
        assert summary1["completed"] == 2 and summary1["skipped"] == 0, summary1

        skip_events: list[dict] = []
        summary2 = engine.run_batch(batch_cfgs, threading.Event(), skip_events.append, skip_completed=True)
        assert summary2["completed"] == 0 and summary2["skipped"] == 2, summary2
        assert sum(1 for e in skip_events if e["type"] == "item_skipped") == 2

        batch_out1.unlink()
        summary3 = engine.run_batch(batch_cfgs, threading.Event(), lambda _e: None, skip_completed=True)
        assert summary3["completed"] == 1 and summary3["skipped"] == 1, summary3

        # 5. CBZ + ComicInfo + __MACOSX filtering + cancel + resumable skip + cross-format
        in_cbz = tmp / "manga_ch1.cbz"
        with zipfile.ZipFile(in_cbz, "w") as zf:
            zf.write(p1, arcname="vol1/02.png")
            zf.write(p2, arcname="vol1/10.png")
            zf.writestr("__MACOSX/._02.png", b"bad")
            zf.writestr("ComicInfo.xml", "<ComicInfo><Title>Test</Title></ComicInfo>")

        cbz_sum, cbz_prev = inspect_input(in_cbz, "cbz")
        assert "2 pages" in cbz_sum and cbz_prev is not None

        cancel_cbz_out = tmp / "cancel_out.cbz"
        cancel_cbz_ev = threading.Event()
        cancel_cbz_ev.set()
        assert (
            engine.run_job(
                ColorizeConfig(
                    input_path=in_cbz,
                    input_mode="cbz",
                    output_path=cancel_cbz_out,
                    device=device,
                    size=576,
                ),
                cancel_cbz_ev,
                lambda _e: None,
            )
            is None
        )
        assert not cancel_cbz_out.exists()
        assert not cancel_cbz_out.with_name("cancel_out.tmp.cbz").exists()

        cbz_out = tmp / "manga_ch1_colored.cbz"
        engine.run_job(
            ColorizeConfig(
                input_path=in_cbz,
                input_mode="cbz",
                output_path=cbz_out,
                device=device,
                size=576,
            ),
            threading.Event(),
            lambda _e: None,
        )
        assert is_complete_cbz(cbz_out, 2)
        with zipfile.ZipFile(cbz_out, "r") as zf:
            names = zf.namelist()
            assert "ComicInfo.xml" in names
            assert "page_0001.png" in names and "page_0002.png" in names
            with Image.open(zf.open("page_0001.png")) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.int16)
                assert np.abs(arr[:, :, 0] - arr[:, :, 2]).mean() > 1.0

        # Resumable skip on CBZ
        cbz_skip_evs: list[dict] = []
        cbz_batch_res = engine.run_batch(
            [
                ColorizeConfig(
                    input_path=in_cbz,
                    input_mode="cbz",
                    output_path=cbz_out,
                    device=device,
                    size=576,
                )
            ],
            threading.Event(),
            cbz_skip_evs.append,
            skip_completed=True,
        )
        assert cbz_batch_res["skipped"] == 1 and cbz_batch_res["completed"] == 0

        # Cross-format conversion: CBZ -> PDF and PDF -> CBZ
        cbz_to_pdf = tmp / "converted.pdf"
        engine.run_job(
            ColorizeConfig(
                input_path=in_cbz,
                input_mode="cbz",
                output_path=cbz_to_pdf,
                device=device,
                size=576,
                page_range="1",
            ),
            threading.Event(),
            lambda _e: None,
        )
        assert is_complete_pdf(cbz_to_pdf, 1)

        pdf_to_cbz = tmp / "converted.cbz"
        engine.run_job(
            ColorizeConfig(
                input_path=in_pdf,
                input_mode="pdf",
                output_path=pdf_to_cbz,
                device=device,
                size=576,
                dpi=120,
                page_range="1",
            ),
            threading.Event(),
            lambda _e: None,
        )
        assert is_complete_cbz(pdf_to_cbz, 1)

        # CBT (TAR comic archive) -> CBZ
        in_cbt = tmp / "archive.cbt"
        with tarfile.open(in_cbt, "w") as tf:
            tf.add(p1, arcname="01.png")
        cbt_out = tmp / "archive_colored.cbz"
        engine.run_job(
            ColorizeConfig(
                input_path=in_cbt,
                input_mode="cbz",
                output_path=cbt_out,
                device=device,
                size=576,
            ),
            threading.Event(),
            lambda _e: None,
        )
        assert is_complete_cbz(cbt_out, 1)

        # Extended image format (.webp) -> _colorized.png
        webp_in = tmp / "page.webp"
        with Image.open(p1) as im:
            im.save(webp_in, format="WEBP")
        webp_out = tmp / "page_colorized.png"
        engine.run_job(
            ColorizeConfig(
                input_path=webp_in,
                input_mode="image",
                output_path=webp_out,
                device=device,
                size=576,
            ),
            threading.Event(),
            lambda _e: None,
        )
        assert webp_out.is_file()

        # 6. ONNX backend verification (when exported models are present)
        if ONNX_GENERATOR_PATH.is_file() and ONNX_DENOISER_PATH.is_file():
            onnx_engine = ColorizerEngine(backend="onnx")
            onnx_out = tmp / "onnx_page1.png"
            onnx_engine.run_job(
                ColorizeConfig(
                    input_path=p1,
                    input_mode="image",
                    output_path=onnx_out,
                    device="auto",
                    size=576,
                ),
                threading.Event(),
                lambda _e: None,
            )
            assert onnx_out.is_file()
            with Image.open(onnx_out) as im:
                arr = np.asarray(im, dtype=np.int16)
                assert np.abs(arr[:, :, 0] - arr[:, :, 2]).mean() > 1.0


def test_web_server_api() -> None:
    sample_dir = ROOT_DIR / "pages_test"
    p1 = sample_dir / "page_0001.png"
    p2 = sample_dir / "page_0002.png"

    controller = AppController(session_token="test-secret-token", auto_boot=True)
    server = MangaHTTPServer(("127.0.0.1", 0), controller)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    try:
        # 1. Unauthenticated /api/state -> 403
        try:
            urllib.request.urlopen(f"{base}/api/state")
            raise AssertionError("Expected 403 for unauthenticated /api/state")
        except urllib.error.HTTPError as err:
            assert err.code == 403

        # 2. Authenticated GET /?token=... sets cookie & serves UI assets
        with opener.open(f"{base}/?token=test-secret-token") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "Manga Colorizer" in html

        for asset in ("/styles.css", "/app.js"):
            with opener.open(f"{base}{asset}") as resp:
                assert resp.status == 200
                assert len(resp.read()) > 100

        # Wait for background boot to reach 'ready'
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            with opener.open(f"{base}/api/state") as resp:
                st = json.loads(resp.read().decode("utf-8"))
                if st["boot"]["phase"] == "ready":
                    break
                if st["boot"]["phase"] == "error":
                    raise AssertionError(f"Boot failed: {st['boot']['error']}")
            time.sleep(0.1)
        else:
            raise AssertionError("Boot did not finish within 30s")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            v10 = tmp / "vol_10.pdf"
            v2 = tmp / "vol_2.pdf"
            _make_pdf_from_images(v10, [p1])
            _make_pdf_from_images(v2, [p2])

            def post_json(endpoint: str, payload: dict | None = None) -> tuple[int, dict]:
                data = json.dumps(payload or {}).encode("utf-8")
                req = urllib.request.Request(
                    f"{base}{endpoint}",
                    data=data,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(req) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))

            # 3. Add paths (natural sort + deduplication)
            code, res = post_json("/api/add-paths", {"paths": [str(v10), str(v2), str(v2)]})
            assert code == 200 and res["added"] == 2
            assert [it["name"] for it in res["queue"]] == ["vol_2.pdf", "vol_10.pdf"]

            # 4. Move & redirect output dir
            first_id = res["queue"][0]["id"]
            second_id = res["queue"][1]["id"]
            _, mv = post_json("/api/queue/move", {"id": second_id, "delta": -1})
            assert [it["name"] for it in mv["queue"]] == ["vol_10.pdf", "vol_2.pdf"]
            post_json("/api/queue/move", {"id": second_id, "delta": 1})

            out_dir = tmp / "colored_out"
            _, od = post_json("/api/output-dir", {"dir": str(out_dir)})
            assert Path(od["queue"][0]["output_path"]) == out_dir / "vol_2_colored.pdf"

            # 5. Preview original returns PNG
            with opener.open(f"{base}/api/preview/original") as resp:
                assert resp.status == 200
                png_bytes = resp.read()
                assert png_bytes.startswith(b"\x89PNG")

            # 6. Validation rejects invalid quality_size
            try:
                post_json("/api/start", {"settings": {"quality_size": 999}})
                raise AssertionError("Expected 400 for invalid quality_size")
            except urllib.error.HTTPError as err:
                assert err.code == 400

            # 7. Drag-and-drop upload endpoint with path-traversal basename sanitization
            img_bytes = p1.read_bytes()
            up_req = urllib.request.Request(
                f"{base}/api/upload",
                data=img_bytes,
                headers={"X-Filename": "../../evil_drop.png"},
                method="POST",
            )
            with opener.open(up_req) as r:
                up_res = json.loads(r.read().decode("utf-8"))
                assert up_res["added"] == 1
                assert up_res["queue"][-1]["name"] == "evil_drop.png"

            # Remove the uploaded item before running PDF batch
            post_json("/api/queue/remove", {"id": up_res["queue"][-1]["id"]})

            # 8. Start batch colorization over HTTP
            post_json(
                "/api/start",
                {
                    "settings": {
                        "quality_size": 576,
                        "dpi": 120,
                        "skip_completed": True,
                        "device": "auto",
                    }
                },
            )
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline:
                with opener.open(f"{base}/api/state") as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                    if not st["is_running"]:
                        break
                time.sleep(0.15)
            else:
                raise AssertionError("Batch job did not finish within 45s")

            assert is_complete_pdf(out_dir / "vol_2_colored.pdf", 1)
            assert is_complete_pdf(out_dir / "vol_10_colored.pdf", 1)

            with opener.open(f"{base}/api/preview/colored") as resp:
                assert resp.status == 200
                assert resp.read().startswith(b"\x89PNG")

            _, clr = post_json("/api/queue/clear")
            assert clr["queue"] == []

            # 9. CBZ add + output-format switch + preview + colorize via HTTP
            cbz_in = tmp / "web_ch1.cbz"
            with zipfile.ZipFile(cbz_in, "w") as zf:
                zf.write(p1, arcname="001.png")
            _, add_cbz = post_json("/api/add-paths", {"paths": [str(cbz_in)]})
            assert add_cbz["added"] == 1
            assert add_cbz["queue"][0]["input_mode"] == "cbz"
            assert Path(add_cbz["queue"][0]["output_path"]).suffix == ".cbz"

            _, fmt_res = post_json("/api/output-format", {"output_format": "pdf"})
            assert Path(fmt_res["queue"][0]["output_path"]).suffix == ".pdf"
            _, fmt_res2 = post_json("/api/output-format", {"output_format": "auto"})
            assert Path(fmt_res2["queue"][0]["output_path"]).suffix == ".cbz"

            with opener.open(f"{base}/api/preview/original") as resp:
                assert resp.status == 200 and resp.read().startswith(b"\x89PNG")

            post_json(
                "/api/start",
                {
                    "settings": {
                        "quality_size": 576,
                        "skip_completed": False,
                        "output_format": "auto",
                    }
                },
            )
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline:
                with opener.open(f"{base}/api/state") as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                    if not st["is_running"]:
                        break
                time.sleep(0.15)
            else:
                raise AssertionError("CBZ web job did not finish within 45s")

            assert is_complete_cbz(out_dir / "web_ch1_colored.cbz", 1)
    finally:
        controller.cleanup()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    test_fast_startup()
    test_unit_helpers()
    test_end_to_end_pipeline()
    test_web_server_api()
    print("ALL TESTS PASSED")
