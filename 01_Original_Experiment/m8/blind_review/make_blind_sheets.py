
























import argparse
import csv
import random
import shutil
import sys
from pathlib import Path

REVIEWERS = ("M1", "M5", "M8")


def load_manifest(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"image_id", "model", "correct", "heatmap_file"}
        if not required.issubset(reader.fieldnames or []):
            sys.exit("manifest 缺少列：%s" % sorted(required - set(reader.fieldnames or [])))
        rows = list(reader)
    if not rows:
        sys.exit("manifest 为空")
    for row in rows:
        row["correct"] = int(row["correct"])
        if row["correct"] not in (0, 1):
            sys.exit("correct 必须是 0/1：%r" % row)

    seen = set()
    for row in rows:
        key = (row["image_id"], row["model"])
        if key in seen:
            sys.exit("manifest 里重复的热图：%s" % (key,))
        seen.add(key)
    return rows


def main():
    parser = argparse.ArgumentParser(description="生成三份盲评表 + 保密映射")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "sheets")
    parser.add_argument("--heatmap-dir", type=Path, default=None,
                        help="M5 热图所在文件夹；提供后热图会被复制改名为盲号文件")
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--reviewers", default=",".join(REVIEWERS))
    args = parser.parse_args()

    rows = load_manifest(args.manifest)
    reviewers = [r.strip() for r in args.reviewers.split(",") if r.strip()]


    rng = random.Random(args.seed)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    mapping = []
    for index, row in enumerate(shuffled, 1):
        mapping.append({
            "blind_id": "H%03d" % index,
            "image_id": row["image_id"],
            "model": row["model"],
            "correct": row["correct"],
            "heatmap_file": row["heatmap_file"],
        })

    secret_dir = args.out_dir / "_secret"
    secret_dir.mkdir(parents=True, exist_ok=True)
    with (secret_dir / "blind_mapping.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["blind_id", "image_id", "model", "correct", "heatmap_file"])
        writer.writeheader()
        writer.writerows(mapping)
    print("!! 保密映射已写入 %s" % (secret_dir / "blind_mapping.csv"))
    print("!! 评审结束前不要打开（M8 本人也是评审，评完自己那份前同样不要看）")


    renamed = {}
    if args.heatmap_dir:
        image_dir = args.out_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        for row in mapping:
            source = args.heatmap_dir / row["heatmap_file"]
            if not source.is_file():
                print("警告：找不到 %s，该图评审表保留原文件名（请确认文件名不含模型名）" % source)
                continue
            target = image_dir / ("%s__%s" % (row["blind_id"], row["image_id"]))
            shutil.copyfile(source, target)
            renamed[row["blind_id"]] = target.name
    elif any(r["model"].lower() in r["heatmap_file"].lower() for r in mapping):
        print("!! 警告：heatmap_file 里含模型名，评审前请用 --heatmap-dir 让脚本重命名，否则盲评失效")


    sheet_dir = args.out_dir
    sheet_dir.mkdir(parents=True, exist_ok=True)
    for position, reviewer in enumerate(reviewers):
        order = mapping[:]
        random.Random(args.seed + 1000 * (position + 1)).shuffle(order)
        path = sheet_dir / ("reviewer_%s.csv" % reviewer)
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["blind_id", "image_id", "heatmap_file", "covers", "notes"])
            for row in order:
                writer.writerow([
                    row["blind_id"], row["image_id"],
                    renamed.get(row["blind_id"], row["heatmap_file"]),
                    "", "",
                ])
        print("评审表：%s（%d 行，顺序与其他评审不同）" % (path, len(order)))

    print("共 %d 张热图，%d 位评审。" % (len(mapping), len(reviewers)))


if __name__ == "__main__":
    main()
