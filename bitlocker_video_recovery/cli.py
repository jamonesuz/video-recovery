from __future__ import annotations

import argparse
import json
import os
import sys

from recovery_engine import (
    CodecProfile,
    RecoveryConfig,
    analyze_reference_file,
    recover_video_file,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Восстановление частично повреждённых видеофайлов после BitLocker по эталонному файлу."
    )
    parser.add_argument(
        "-r", "--reference", required=True, help="Путь к целому эталонному видеофайлу"
    )
    parser.add_argument(
        "-i",
        "--inputs",
        nargs="+",
        required=True,
        help="Один или несколько повреждённых видеофайлов",
    )
    parser.add_argument(
        "-o", "--output-dir", default="./recovered", help="Папка для сохранения результатов"
    )
    parser.add_argument(
        "-b",
        "--block-size",
        type=int,
        default=65536,
        help="Размер блока анализа в байтах (по умолчанию 65536 = 64 КиБ)",
    )
    parser.add_argument(
        "-e",
        "--entropy-threshold",
        type=float,
        default=7.92,
        help="Порог энтропии Шеннона для отсева BitLocker-блоков (по умолчанию 7.92)",
    )
    parser.add_argument(
        "-p",
        "--profile",
        choices=["auto", "prores", "hevc", "h264", "raw"],
        default="auto",
        help="Профиль формата/кодека (по умолчанию auto)",
    )
    parser.add_argument(
        "--json", action="store_true", help="Вывести результат в формате JSON"
    )

    args = parser.parse_args()
    ref = analyze_reference_file(args.reference)
    cfg = RecoveryConfig(
        block_size=args.block_size,
        entropy_threshold=args.entropy_threshold,
        profile=CodecProfile(args.profile),
    )

    results = []
    for path in args.inputs:
        res = recover_video_file(path, ref, args.output_dir, cfg)
        results.append(res)

    if args.json:
        print(
            json.dumps(
                {
                    "reference": ref.to_dict(),
                    "results": [r.to_dict() for r in results],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(f"=== Эталон: {ref.file_name} ({ref.container.value} / {ref.codec_description}) ===")
        for r in results:
            status = "OK" if r.success else f"FAIL ({r.error})"
            print(f"\nФайл: {r.source_path} -> {status}")
            print(
                f"  Блоки: всего={r.total_blocks}, сохранено={r.kept_blocks}, "
                f"отсеяно BitLocker={r.filtered_encrypted_blocks}, пустых={r.filtered_empty_blocks}"
            )
            print(f"  Восстановлено кадров/секций: {r.recovered_frames_or_units}")
            if r.output_path:
                print(f"  Выходной файл: {r.output_path}")
            for line in r.logs:
                print(f"  [LOG] {line}")

    return 0 if all(r.success for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
