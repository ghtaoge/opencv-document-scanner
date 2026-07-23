from pathlib import Path


HTML = Path("app/static/index.html").read_text(encoding="utf-8")
CSS = Path("app/static/styles.css").read_text(encoding="utf-8")


def test_workbench_exposes_every_application_state() -> None:
    for element_id in (
        "screen-idle",
        "screen-camera",
        "screen-editor",
        "screen-result",
        "editor-canvas",
        "result-image",
        "status-message",
    ):
        assert f'id="{element_id}"' in HTML


def test_controls_are_semantic_and_accessible() -> None:
    assert 'accept="image/jpeg,image/png,image/webp"' in HTML
    assert 'aria-label="关闭摄像头"' in HTML
    assert 'aria-label="恢复自动检测边缘"' in HTML
    assert 'id="camera-upload-button"' in HTML
    for mode in ("original", "enhanced", "sharpen", "gray", "bw"):
        assert f'data-mode="{mode}"' in HTML


def test_layout_has_stable_canvas_and_mobile_breakpoint() -> None:
    assert "aspect-ratio:" in CSS
    assert "touch-action: none" in CSS
    assert "@media (max-width: 760px)" in CSS
    assert "overflow-x: auto" in CSS
    assert "letter-spacing: 0" in CSS
