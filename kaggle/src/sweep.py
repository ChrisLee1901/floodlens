"""Train the runs of configs/sweep.toml (Phase 2B), each in its own folder, by train.start.

The one-GPU runs go side by side, one per GPU; the others come after them, one at a time. The output
holds every run so far: the next session copies them all and trains only what is not finished.
"""

import json
import queue
import shutil
import threading
import tomllib
from pathlib import Path

import torch
import train
from data_aux import PARTS
from session import Session, find, need, work_dir

import data
from floodlens.preprocess import LAYER


def main(
    work: Path | None = None,
    previous: Path | None = None,
    unpacked: Path = Path("/tmp/tiles"),
    gpus: int | None = None,
) -> dict:
    work = work or work_dir("sweep")
    work.mkdir(parents=True, exist_ok=True)
    previous = previous or find("sweep")
    number = 1
    if previous:
        number += json.loads((previous / "progress.json").read_text("utf-8"))["session"]
        # also the runs sweep.toml no longer lists: the next session sees only this output
        for folder in filter(Path.is_dir, previous.iterdir()):
            shutil.copytree(folder, work / folder.name, copy_function=shutil.copyfile)
    session = Session(work, "sweep", number=number)
    session.write(finished=False)
    runs = list(tomllib.loads(train.SWEEP.read_text("utf-8"))["runs"])
    for run in runs:
        train.stored_config(run, work)  # also of the finished ones, which are not started again
    todo = [r for r in runs if not train.ended(work / r).get("finished")]
    if not todo:  # before unpacking: then a code change costs a minute, not a quarter of an hour
        session.write(finished=True)
        return train.ended(work)
    configs = [train.run_config(r) for r in todo]
    extra = any(c["tiles"] > len(data.split_tiles("train")) for c in configs)  # E1
    data.unpack(need("data"), unpacked)
    if extra:
        data.unpack([need("data_extra")], unpacked)
    # the layers the runs' extra channels are made from, joined from every mounted part
    layers = {LAYER[c["name"]] for config in configs for c in config.get("channels", [])}
    layers |= {"passes" for c in configs if c["mix_pre"]}
    skipped = {"timing"} if extra else {"timing", "stats_extra"}  # minutes of GPU time
    parts = [f for p in PARTS if p not in skipped and (f := find(f"aux_{p}"))]
    for layer in sorted(layers):
        data.unpack([f / layer for f in parts if (f / layer).is_dir()], unpacked / layer)

    errors: list[str] = []
    out_of_time = threading.Event()

    def one(run: str, gpu: int | None) -> None:
        try:
            done, error = train.start(run, work, unpacked, previous, gpu)
        except Exception as e:  # the other runs go on
            done, error = False, f"{type(e).__name__}: {e}"
        if done:  # 230 MB that the next session would copy
            (work / run / "checkpoint.pt").unlink(missing_ok=True)
        elif error:
            errors.append(f"{run}: {error}")
        else:
            out_of_time.set()

    alone: queue.SimpleQueue[str] = queue.SimpleQueue()
    for run in todo:
        if train.run_config(run)["gpus"] == 1:
            alone.put(run)

    def worker(gpu: int) -> None:
        while not out_of_time.is_set():
            try:
                run = alone.get_nowait()
            except queue.Empty:
                return
            one(run, gpu)

    count = gpus or max(1, torch.cuda.device_count())
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for run in todo:
        if train.run_config(run)["gpus"] != 1 and not out_of_time.is_set():
            one(run, None)

    finished = not errors and all(train.ended(work / r).get("finished") for r in todo)
    session.write(finished=finished, **({"error": "; ".join(errors)} if errors else {}))
    return train.ended(work)


if __name__ == "__main__":
    main()
