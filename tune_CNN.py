import os
import json
import copy
import torch
import torch.nn as nn
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

# Import your existing pipeline components from Scratch_CNN.py
from Scratch_CNN import (
    CONFIG,
    SpatialChannelSE,
    DMEOCTNet,
    build_dataloaders,
    train_one_epoch,
    evaluate,
    seed_everything,
)


def build_tuned_model(se_reduction, dropout, device):
    """Instantiates DMEOCTNet and applies trial-specific SE reduction and dropout."""
    model = DMEOCTNet(num_classes=2, in_channels=1)

    # Swap scSE modules in stages 1-4 to test the trial's SE reduction ratio
    stage_configs = [
        (model.stage1, 32),
        (model.stage2, 64),
        (model.stage3, 128),
        (model.stage4, 128),
    ]
    for stage, out_ch in stage_configs:
        stage.block[-1] = SpatialChannelSE(out_ch, reduction=se_reduction)

    model.classifier[0].p = dropout
    return model.to(device)


def run_optuna_study(base_cfg, n_trials=25, timeout=None):
    os.makedirs(base_cfg["output_dir"], exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Optuna optimization on device: {device} | Target trials: {n_trials}\n")

    # Build dataloaders once and reuse across all trials
    train_loader, val_loader, _ = build_dataloaders(base_cfg)

    best_ckpt_path = os.path.join(base_cfg["output_dir"], "best_optuna_dme_octnet.pth")
    best_study_val_loss = float("inf")

    def objective(trial):
        nonlocal best_study_val_loss

        # 1. Sample hyperparameters
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 2e-2, log=True)
        dropout = trial.suggest_float("dropout", 0.15, 0.55, step=0.05)
        label_smoothing = trial.suggest_categorical("label_smoothing", [0.0, 0.05, 0.1])
        se_reduction = trial.suggest_categorical("se_reduction", [4, 8, 16])

        # Keep initialization deterministic per trial for fair comparison
        seed_everything(base_cfg["seed"] + trial.number)

        model = build_tuned_model(se_reduction=se_reduction, dropout=dropout, device=device)
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=base_cfg["epochs"], eta_min=1e-6
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        trial_best_loss = float("inf")
        trial_best_acc = 0.0
        trial_best_epoch = 0

        for epoch in range(1, base_cfg["epochs"] + 1):
            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                base_cfg["accum_steps"],
            )
            val_loss, val_acc, _, _, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            if val_loss < trial_best_loss:
                trial_best_loss = val_loss
                trial_best_acc = val_acc
                trial_best_epoch = epoch

                # Save weights only if this beats every previous trial in the study
                if val_loss < best_study_val_loss:
                    best_study_val_loss = val_loss
                    torch.save(copy.deepcopy(model.state_dict()), best_ckpt_path)

            # 2. Report intermediate validation loss to Optuna for pruning
            trial.report(val_loss, step=epoch)
            if trial.should_prune():
                print(
                    f"[Trial {trial.number:02d}] Pruned at epoch {epoch:02d} "
                    f"(val_loss={val_loss:.4f})"
                )
                raise optuna.TrialPruned()

        # Store extra diagnostic metrics on the trial object
        trial.set_user_attr("best_val_acc", round(float(trial_best_acc), 4))
        trial.set_user_attr("best_epoch", trial_best_epoch)

        return trial_best_loss

    # MedianPruner waits 5 warmup epochs per trial, and requires 4 completed trials
    # before pruning subsequent trials whose val_loss exceeds the median.
    pruner = MedianPruner(n_startup_trials=4, n_warmup_steps=5, interval_steps=1)
    sampler = TPESampler(seed=base_cfg["seed"])

    study = optuna.create_study(
        study_name="dme_octnet_tuning",
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, gc_after_trial=True)

    # ==========================================
    # EXPORT STUDY RESULTS & BEST PARAMS
    # ==========================================
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]

    print("\n" + "=" * 60)
    print(f"OPTUNA STUDY COMPLETE | Completed: {len(completed)} | Pruned: {len(pruned)}")
    print("=" * 60)

    best_trial = study.best_trial
    summary = {
        "best_trial_number": best_trial.number,
        "best_val_loss": round(float(best_trial.value), 4),
        "best_val_acc": best_trial.user_attrs.get("best_val_acc"),
        "best_epoch": best_trial.user_attrs.get("best_epoch"),
        "best_params": best_trial.params,
        "checkpoint_path": best_ckpt_path,
    }

    print(f"Best Trial #{summary['best_trial_number']}")
    print(f"Best Val Loss : {summary['best_val_loss']:.4f}")
    print(f"Best Val Acc  : {summary['best_val_acc']}")
    print(f"Best Epoch    : {summary['best_epoch']}")
    print("Best Hyperparameters:")
    for k, v in best_trial.params.items():
        print(f"  {k}: {v}")

    # Save best parameters JSON
    best_json_path = os.path.join(base_cfg["output_dir"], "optuna_best_params.json")
    with open(best_json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # Save full trial table to CSV (requires pandas, or falls back cleanly)
    csv_path = os.path.join(base_cfg["output_dir"], "optuna_trials.csv")
    df = study.trials_dataframe()
    df.to_csv(csv_path, index=False)

    print(f"\nSaved best checkpoint -> {best_ckpt_path}")
    print(f"Saved best params     -> {best_json_path}")
    print(f"Saved trials table    -> {csv_path}")

    return study


if __name__ == "__main__":
    run_optuna_study(CONFIG, n_trials=25)