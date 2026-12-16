# VLA-JEPA · Виталя

VLA-JEPA — предварительное название направления. Подтвердите выбранную реализацию и ревизию перед первым запуском. Рабочий кандидат — [lerobot/VLA-JEPA-Pretrain](https://huggingface.co/lerobot/VLA-JEPA-Pretrain).

Для real-only используйте [общее разбиение](../real_split.json). Для указанной базы проверьте адаптацию слоёв входа состояния и входа/выхода действий под шесть каналов SO-101 и порядок камер `front`, `wrist`. При использовании LeRobot перенос на другую размерность описан через `reinit_modules`. [Документация VLA-JEPA](https://huggingface.co/docs/lerobot/en/vla_jepa#fine-tuning-on-a-different-embodiment)

Артефакты первого запуска — `storage/runs/vla-jepa/real-only/<run-id>/`. [Общий порядок работы](../README.md)
