import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="floodlens", description="Flood water maps for Vietnam from Sentinel-1 radar."
    )
    parser.parse_args(argv)
    parser.print_help()
