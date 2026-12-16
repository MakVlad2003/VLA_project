# π₀.₅ · Влад

Базовый checkpoint — [lerobot/pi05_base](https://huggingface.co/lerobot/pi05_base). Первый прогон — real-only по [общему разбиению](../real_split.json), LeRobot/PyTorch и LoRA в BF16. Для токенизатора требуется доступ к PaliGemma на Hugging Face. [Руководство π₀.₅](https://huggingface.co/docs/lerobot/en/pi05) · [LeRobot PEFT](https://huggingface.co/docs/lerobot/en/peft_training#other-policies)

1. Зафиксировать версии LeRobot, PyTorch и ревизию весов в конфиге прогона.
2. На согласованной GPU сделать 50–100 шагов. Сохранить checkpoint, загрузить его и сверить команды на записанном эпизоде. Записать VRAM и время шага.
3. После real-only прогона подготовить sim-only и sim+real с тем же базовым checkpoint, когда будет проверено соответствие команд.

Артефакты первого запуска — `storage/runs/pi05/real-only/<run-id>/`. [Общий порядок работы](../README.md)
