from pathlib import Path

import cv2

from tests.image_factory import make_document_image, make_no_document_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "tests" / "fixtures"


def write_image(path: Path, image) -> None:
    ok = cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError(f"Unable to write {path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    document, _ = make_document_image(1200, 900)
    background = make_no_document_image(1200, 900)
    paths = [
        OUTPUT_DIR / "generated-document.jpg",
        OUTPUT_DIR / "generated-background.jpg",
    ]
    write_image(paths[0], document)
    write_image(paths[1], background)
    for path in paths:
        print(path.resolve())


if __name__ == "__main__":
    main()
