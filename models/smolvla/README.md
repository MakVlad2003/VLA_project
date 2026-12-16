# SmolVLA · Данила

Базовый checkpoint — [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base). Для первого real-only прогона использовать общий [список эпизодов](../real_split.json) и обе камеры. [Руководство SmolVLA](https://huggingface.co/docs/lerobot/en/smolvla)

В репозитории есть [ранний пилот SmolVLA](../../code/night/README.md) с отдельной подготовкой кадров и [зафиксированными ревизиями](../../instructions_for_agents/WEIGHTS.md#пилот-real-only). Можно взять его настройки за основу или использовать штатный LeRobot. Запишите фактическую команду и конфиг выбранного запуска в этой папке.

Артефакты первого запуска — `storage/runs/smolvla/real-only/<run-id>/`. [Общий порядок работы](../README.md)
