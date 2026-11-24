"""Replay the late validation drop and compare two AdamW rates from epoch 6."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import sys
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("original", "fusion3"), default="original")
    args = parser.parse_args()
    previous, output = args.previous.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    status = output / "STATUS.txt"
    with status.open("x") as stream:
        stream.write("REPLAYING\n")
    try:
        run(previous, output, status, args.mode)
    except Exception:
        status.write_text("FAILED\n" + traceback.format_exc(), encoding="utf-8")
        raise


def run(previous, output, status, mode):
    base = previous.parent / "stage2_20261119"
    sys.path.insert(0, str(base))
    import followup as f
    import run_stage2 as s
    from torch.utils.data import DataLoader, Subset

    torch = s.torch
    np = s.np
    manifest = json.loads((previous / "development_protocol.json").read_text())
    baseline = json.loads((base / "development_protocol.json").read_text())
    assert {k: manifest[k] for k in baseline if k != "seed"} == {
        k: v for k, v in baseline.items() if k != "seed"}
    f.SEED = s.SEED = manifest["seed"]
    f.OUT = s.OUT = output
    names, _, patients = s.case_groups()
    assert patients == manifest["holdout"]
    indices = {name: i for i, name in enumerate(names)}
    centers = [indices[name] for name in manifest["centers"]]
    assert len(set(centers)) == 448

    def volumes():
        for case in patients:
            cache = base / "dev_resized"
            yield (case, np.load(cache / f"{case}_images.npy", mmap_mode="r"),
                   np.load(cache / f"{case}_labels.npy", mmap_mode="r"))

    f.val_volumes = volumes
    model = f.load_model(mode)
    target = 4

    def evaluate(name, epoch, lr=None, train_loss=None):
        rows, preds = f.eval_dev(model, mode)
        for row, (_, _, truth) in zip(rows, volumes()):
            predicted = preds[row["case"]]
            true_kidney, pred_kidney = truth == target, predicted == target
            row["right_kidney_recall"] = float(np.count_nonzero(true_kidney & pred_kidney)
                                                / np.count_nonzero(true_kidney))
            row["right_kidney_hd95_vox"] = f.hd95(true_kidney, pred_kidney)
        f.write_rows(f"{name}_epoch_{epoch}_dev.csv", rows)
        result = dict(epoch=epoch, lr=lr, train_loss=train_loss,
                      **{k: float(np.mean([r[k] for r in rows])) for k in (
                          "macro_dice", "right_kidney", "right_kidney_recall", "right_kidney_hd95_vox")})
        s.log(f"{name} {result}")
        return result

    replay = []
    for epoch in (6, 8):
        checkpoint = previous / f"{mode}_epoch_{epoch}.pth"
        if mode == "fusion3" and not checkpoint.exists():
            if epoch == 6:
                checkpoint = previous / "fusion3_best.pth"
            else:
                # The original fusion3 run retained its final scores, but only saved its best weights.
                recorded = previous / "fusion3_epoch_8_dev.csv"
                with recorded.open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                assert [row["case"] for row in rows] == patients
                result = dict(epoch=epoch, source=recorded.name,
                              macro_dice=float(np.mean([float(r["macro_dice"]) for r in rows])))
                s.log(f"historical {result}")
                replay.append(result)
                continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert state["epoch"] == epoch and state["seed"] == s.SEED
        model.load_state_dict(state["model"])
        del state
        replay.append(dict(evaluate("replay", epoch), source=checkpoint.name))
    s.report("replay.json", replay)
    if replay[0]["macro_dice"] - replay[1]["macro_dice"] < 0.10:
        status.write_text("REPLAY_NEEDS_REVIEW\n")
        return

    weights = base / "maxvit_imagenet.pth"
    digest = f.file_hash(weights)
    assert digest == json.loads((previous / "initialization.json").read_text())["checkpoint_sha256"]
    s.seed()
    model = f.load_model(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    if mode == "fusion3":
        shared_init = previous / "shared_init.pth"
        pretrained = torch.load(shared_init, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(pretrained, strict=False)
        assert missing and all(k.startswith("cross_slice_fusion.") for k in missing) and not unexpected
    else:
        pretrained = torch.load(weights, map_location="cpu", weights_only=True)
        missing, unexpected = model.backbone.backbone.load_state_dict(pretrained, strict=False)
        assert not missing and all(k.startswith("head.") for k in unexpected)
    del pretrained
    training = s.train_data(mode, s.iaa.Affine(
        rotate=(-10, 10), translate_percent={"x": (-.04, .04), "y": (-.04, .04)}))
    shuffle = torch.Generator().manual_seed(s.SEED)
    loader = DataLoader(Subset(training, centers), batch_size=1,
                        shuffle=True, num_workers=0, generator=shuffle)

    def train_epoch(name, epoch):
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        losses = []
        for step, batch in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = s.loss_fn(model(batch["image"].float().cuda()), batch["label"][:, 0].long().cuda())
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if step % 128 == 0:
                s.log(f"{name} epoch {epoch}, {step}/{len(loader)}, loss {np.mean(losses):.4f}")
        return float(np.mean(losses))

    status.write_text("RUNNING shared epochs 1-6\n")
    s.log(f"START mode={mode}, seed={s.SEED}, GPU={torch.cuda.get_device_name()}, training centers={len(centers)}")
    results = {}
    for epoch in range(1, 7):
        loss = train_epoch("shared", epoch)
        if epoch in (2, 4, 6):
            results[f"shared_{epoch}"] = evaluate("shared", epoch, 3e-4, loss)
            s.report("comparison.json", results)

    boundary = output / "shared_epoch_6.pth"
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                    shuffle_rng=shuffle.get_state(), python_rng=s.random.getstate(),
                    numpy_rng=np.random.get_state(), imgaug_rng=deepcopy(s.ia.random.get_global_rng().state),
                    augmentation=deepcopy(training.img_aug)), boundary)
    # This checkpoint was just written locally and includes the Python RNG and augmenter.
    snapshot = torch.load(boundary, map_location="cpu", weights_only=False)
    for name, lr in (("constant", 3e-4), ("half", 1.5e-4)):
        status.write_text(f"RUNNING {name} epochs 7-8\n")
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(deepcopy(snapshot["optimizer"]))
        for group in optimizer.param_groups:
            group["lr"] = lr
        training.img_aug = deepcopy(snapshot["augmentation"])
        s.ia.random.get_global_rng().state = deepcopy(snapshot["imgaug_rng"])
        s.random.setstate(snapshot["python_rng"])
        np.random.set_state(snapshot["numpy_rng"])
        torch.set_rng_state(snapshot["cpu_rng"])
        torch.cuda.set_rng_state_all(snapshot["cuda_rng"])
        shuffle.set_state(snapshot["shuffle_rng"])
        for epoch in (7, 8):
            loss = train_epoch(name, epoch)
            results[f"{name}_{epoch}"] = evaluate(name, epoch, lr, loss)
            torch.save(model.state_dict(), output / f"{name}_epoch_{epoch}.pth")
            s.report("comparison.json", results)
    status.write_text("COMPLETE\n")


if __name__ == "__main__":
    main()
