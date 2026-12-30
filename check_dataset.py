from collections import Counter
import hashlib
from pathlib import Path
from PIL import Image, UnidentifiedImageError

DATASET_DIR = Path("activity_dataset")
CLASSES = ["standing", "walking"]
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash for near-duplicate detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | int(pixels[row_start + col] > pixels[row_start + col + 1])
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def main() -> None:
    if not DATASET_DIR.exists():
        print(f"ERROR: Dataset directory not found: {DATASET_DIR.resolve()}")
        return

    print(f"Inspecting dataset at: {DATASET_DIR.resolve()}\n")

    valid_items = []
    corrupt_files = []
    non_image_files = []
    mode_counts = Counter()
    small_images = []
    aspect_warnings = []
    widths, heights = [], []

    for cls in CLASSES:
        cls_dir = DATASET_DIR / cls
        if not cls_dir.exists():
            print(f"ERROR: Missing class folder: {cls_dir}")
            continue

        files = sorted(p for p in cls_dir.iterdir() if p.is_file())
        ext_counts = Counter(p.suffix.lower() for p in files)
        print(f"Class '{cls}': {len(files)} files | Extensions: {dict(ext_counts)}")

        for path in files:
            if path.suffix.lower() not in VALID_EXTENSIONS:
                non_image_files.append(path)
                continue

            if path.stat().st_size == 0:
                corrupt_files.append((path, "Empty file (0 bytes)"))
                continue

            try:
                with Image.open(path) as img:
                    img.verify()
                with Image.open(path) as img:
                    img.load()
                    mode = img.mode
                    w, h = img.size
                    dh = dhash(img)
                mode_counts[mode] += 1
                widths.append(w)
                heights.append(h)

                if w < 100 or h < 100:
                    small_images.append((path, (w, h)))
                ratio = max(w / h, h / w) if min(w, h) > 0 else float("inf")
                if ratio > 3.0:
                    aspect_warnings.append((path, (w, h), round(ratio, 2)))

                valid_items.append({
                    "class": cls,
                    "path": path,
                    "rel": f"{cls}/{path.name}",
                    "size": (w, h),
                    "mode": mode,
                    "sha256": file_sha256(path),
                    "dhash": dh,
                })
            except (UnidentifiedImageError, OSError, SyntaxError) as exc:
                corrupt_files.append((path, f"{type(exc).__name__}: {exc}"))

    print(f"\nValid readable images: {len(valid_items)}")
    print(f"Color modes: {dict(mode_counts)}")
    if widths and heights:
        print(
            f"Width range: {min(widths)}px – {max(widths)}px | "
            f"Height range: {min(heights)}px – {max(heights)}px"
        )

    # Non-image / corrupt
    print(f"\nNon-image files: {len(non_image_files)}")
    for p in non_image_files:
        print(f"  - {p}")

    print(f"Corrupt / unreadable files: {len(corrupt_files)}")
    for p, reason in corrupt_files:
        print(f"  - {p}: {reason}")

    # Small / extreme aspect ratio
    print(f"Very small images (<100px side): {len(small_images)}")
    for p, sz in small_images:
        print(f"  - {p}: {sz[0]}x{sz[1]}")

    print(f"Extreme aspect ratio (>3:1): {len(aspect_warnings)}")
    for p, sz, ratio in aspect_warnings:
        print(f"  - {p}: {sz[0]}x{sz[1]} (ratio {ratio})")

    # Exact duplicates
    by_hash = {}
    for item in valid_items:
        by_hash.setdefault(item["sha256"], []).append(item)

    exact_dup_groups = [group for group in by_hash.values() if len(group) > 1]
    exact_within = []
    exact_cross = []
    for group in exact_dup_groups:
        classes_in_group = {g["class"] for g in group}
        if len(classes_in_group) > 1:
            exact_cross.append(group)
        else:
            exact_within.append(group)

    print(f"\nExact duplicate groups (same file bytes): {len(exact_dup_groups)}")
    print(f"  - Within same class: {len(exact_within)}")
    for group in exact_within:
        print("      " + " == ".join(g["rel"] for g in group))
    print(f"  - Across classes (CONFLICT): {len(exact_cross)}")
    for group in exact_cross:
        print("      " + " == ".join(g["rel"] for g in group))

    # Near-duplicates (dHash Hamming distance <= 5, excluding exact duplicates)
    near_within = []
    near_cross = []
    threshold = 5
    for i in range(len(valid_items)):
        for j in range(i + 1, len(valid_items)):
            a, b = valid_items[i], valid_items[j]
            if a["sha256"] == b["sha256"]:
                continue
            dist = hamming_distance(a["dhash"], b["dhash"])
            if dist <= threshold:
                entry = (a["rel"], b["rel"], dist, a["size"], b["size"])
                if a["class"] == b["class"]:
                    near_within.append(entry)
                else:
                    near_cross.append(entry)

    near_within.sort(key=lambda x: x[2])
    near_cross.sort(key=lambda x: x[2])

    print(f"\nNear-duplicate pairs (dHash distance <= {threshold}): {len(near_within) + len(near_cross)}")
    print(f"  - Within same class: {len(near_within)}")
    for r1, r2, dist, s1, s2 in near_within:
        print(f"      dist={dist}: {r1} ({s1[0]}x{s1[1]})  ~  {r2} ({s2[0]}x{s2[1]})")
    print(f"  - Across classes (REVIEW): {len(near_cross)}")
    for r1, r2, dist, s1, s2 in near_cross:
        print(f"      dist={dist}: {r1} ({s1[0]}x{s1[1]})  ~  {r2} ({s2[0]}x{s2[1]})")

    # Quick summary
    per_class = Counter(item["class"] for item in valid_items)
    print("\n--- Summary ---")
    for cls in CLASSES:
        print(f"  {cls}: {per_class[cls]} valid images")
    if not corrupt_files and not non_image_files and not exact_cross and not exact_within and not near_within and not near_cross:
        print("Dataset looks clean and ready for Step 2/3!")
    else:
        print("Review the flagged items above before training (no files were modified or deleted).")


if __name__ == "__main__":
    main()
