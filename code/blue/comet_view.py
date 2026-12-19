"""Create a separate dashboard without replacing any personal or unsaved layouts."""
from pathlib import Path
import time

from comet_ml.views import Section, bar_panel, build_view, global_config, line_panel

from upload_metrics import API_URL, PROJECT, WORKSPACE, connect

TITLE = "SO-101 Live"


def layout():
    def line(key, title, x="step"):
        return line_panel(key, name=title, x=x, locked=True, sample_size=1000)

    sections = [
        Section("01   Обучение и валидация", [
            line("train_loss", "Train loss · шаг"),
            line("val_loss", "Validation loss · эпоха", "epoch"),
            bar_panel("val_loss", name="Последний val_loss"),
            line(["train_probe_loss", "val_loss"], "Train и val · фиксированные окна", "epoch"),
            line("lr", "Learning rate"),
            line("grad_norm", "Норма градиента"),
        ]),
        Section("02   Захват и отпускание · val", [
            line("val_close_hits", "Захват вовремя · из 100", "epoch"),
            line("val_release_hits", "Отпускание вовремя · из 100", "epoch"),
            line("val_release_gripper_mae", "MAE захвата при отпускании", "epoch"),
            line("val_joint_mae", "MAE суставов · градусы", "epoch"),
            line("val_gripper_mae", "MAE команды захвата", "epoch"),
            line("best_epoch", "Лучшая эпоха", "epoch"),
        ]),
        Section("03   Активность · GPU 1 π₀.₅ · GPU 6 JEPA · GPU 7 SmolVLA", [
            line("logged_step", "Последний шаг в журнале", "wall"),
            line("gpu_util_pct", "Загрузка GPU · %", "wall"),
            line("gpu_memory_gib", "Память GPU · ГиБ", "wall"),
            line("examples_per_second", "Примеров в секунду"),
            line("epoch_seconds", "Эпоха с валидацией · с", "epoch"),
            line("early_val_rise", "Повышенная ошибка val · из 3", "epoch"),
        ]),
        Section("04   VLA-JEPA · составляющие loss", [
            line(["train_action_loss", "val_action_loss"], "Действия"),
            line(["train_wm_loss", "val_wm_loss"], "Предсказание видео"),
        ], columns=2),
        Section("05   Test · один раз после выбора модели", [
            bar_panel("test_loss", name="Test loss"),
            bar_panel("test_close_hits", name="Захват · из 100"),
            bar_panel("test_release_hits", name="Отпускание · из 100"),
            bar_panel("test_joint_mae", name="MAE суставов · градусы"),
            bar_panel("test_gripper_mae", name="MAE команды захвата"),
            bar_panel("test_release_gripper_mae", name="MAE при отпускании"),
        ], expanded=False),
    ]
    return build_view(TITLE, sections, config=global_config(sample_size=1000))


def main():
    key = Path("storage/runs/blue-so101-v1/smolvla/blue-base-01/comet.id").read_text().strip()
    with connect() as s:
        def read(endpoint, **params):
            r = s.get(API_URL + endpoint, params=params, timeout=(3, 10))
            r.raise_for_status()
            return r.json()

        meta = read("experiment/metadata", experimentKey=key)
        if meta["workspaceName"] != WORKSPACE or meta["projectName"] != PROJECT:
            raise ValueError("unexpected project")
        pid = meta["projectId"]

        def saved():
            return [v for v in read("views/get-all", projectId=pid)["views"]
                    if v["template_name"] == TITLE]

        if not saved():
            payload = layout().to_upsert_payload(pid)
            payload["isAutoRefreshEnabled"] = True
            response = s.post(API_URL + "write/views/upsert", json=payload, timeout=(3, 15))
            response.raise_for_status()
            time.sleep(1)
        view, = saved()
        panels = [p for section in view["v3"]["sections"] for p in section["panels"]]
        print(TITLE, view["template_id"], "auto-refresh", view["isAutoRefreshEnabled"],
              "panels", len(panels), "metrics", [p.get("selectedYAxis") or p.get("metricName") for p in panels])
        if not any(p.get("selectedYAxis") == "val_loss" for p in panels):
            raise ValueError("validation chart missing")


if __name__ == "__main__":
    main()
