from __future__ import annotations

from main_review import build_tuning_argparser, run_review_tuning


def main():
    parser = build_tuning_argparser()
    run_review_tuning(parser.parse_args())


if __name__ == "__main__":
    main()
