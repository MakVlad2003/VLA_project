# SmolVLA · Данила

## Синий квадрат на node207-28

[Точка входа](train.py) использует базовую SmolVLA и [единый корпус](../../instructions_for_agents/BLUE_TRAINING.md). Проверка из корня проекта — `bash code/blue/run.sh smolvla check`. Она загружает модель локально и получает на CPU 50 шестимерных команд для каждого наблюдения. При общей оценке учитываются первые семь. Режимы `train`, `val` и `test` описаны в [протоколе](../../instructions_for_agents/BLUE_RUNBOOK.md). В серии blue-base-01 эпохи 1–80 выполнены на GPU 7, 81–95 на GPU 1. С эпохи 96 SmolVLA работает на общей GPU 4.

На NFS в `storage/runtime/smolvla/` сверены по SHA-256 37 файлов с mark-pc. Список находится в `mark-files.json`.

- `models/lerobot/smolvla_base/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6` содержит полные веса с визуально-языковой моделью.
- `models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/4cde9d208e19519c36917aa170fffc7e381aa0ad` содержит токенизатор и конфигурацию.
- В `reference/` сохранены код подготовки и обучения коллеги, настройки аугментации и веса V2 шага 15 000. Это архив без полного состояния оптимизатора. Для нового эксперимента его не загружать.

Среда LeRobot 0.7.0 общая с VLA-JEPA. Дополнительные `num2words==0.5.14` и `docopt==0.6.2` установлены в `packages/` и подключаются только в процессе SmolVLA. Если их потребуется восстановить, после проверки NFS оператор может выполнить `bash models/smolvla/setup.sh`.

## Архив real-only

Базовый checkpoint — [lerobot/smolvla_base](https://huggingface.co/lerobot/smolvla_base). Для первого real-only прогона использовать общий [список эпизодов](../../code/real_split.json) и обе камеры. [Руководство SmolVLA](https://huggingface.co/docs/lerobot/en/smolvla)

В репозитории есть [ранний пилот SmolVLA](../../code/night/README.md) с отдельной подготовкой кадров и [зафиксированными ревизиями](../../instructions_for_agents/WEIGHTS.md#пилот-real-only). Можно взять его настройки за основу или использовать штатный LeRobot. Запишите фактическую команду и конфиг выбранного запуска в этой папке.

Артефакты первого запуска — `storage/runs/smolvla/real-only/<run-id>/`. [Общий порядок работы](../../instructions_for_agents/MODELS.md)
