# VLA-JEPA для SO-101

Для сравнения с π₀.₅ и SmolVLA в ветке `MakVlad2003` используем [Pretrain с world model](train.py). Из корня проекта выполнить `bash code/blue/run.sh vla-jepa check` для локальной проверки на CPU. Режимы `train`, `val` и `test` приведены в [общем протоколе](../../instructions_for_agents/BLUE_RUNBOOK.md). SO101-30 — альтернативная инициализация той же архитектуры вне основного сравнения.

## Рабочее место node207-28

В ветке Влада на NFS выделен каталог `/mnt/aicenter1-datasets/makarov_vd_VLA_node207-28/vla-jepa`. В нём `venv` для JEPA, `uv` для пакетов, `models` для весов. Окружение π₀.₅ остаётся отдельным. Веса, временные файлы и журналы в Git не добавлять. Обе версии и компоненты Qwen и V-JEPA размещены в подкаталогах `models/<организация>/<модель>/<ревизия>`. 26 файлов, 16 609 734 719 байт. У четырёх крупных файлов сверены SHA-256 по Hub, у малых файлов — Git blob ID или LFS SHA-256. Список для проверки — `models/manifest.json` внутри каталога JEPA на NFS.

### Штатная загрузка двух вариантов на синем наборе

Следующие команды проверяют совместимость с LeRobot. Штатный CLI без адаптации выборки меняет порядок и число примеров. Для общего эксперимента использовать `code/blue/run.sh`.

В [руководстве LeRobot](https://huggingface.co/docs/lerobot/vla_jepa#training) флаг `--policy.type=vla_jepa` задаёт обучение с нуля, а `--policy.path` выбирает начальные веса для дообучения. [Карточка Pretrain](https://huggingface.co/lerobot/VLA-JEPA-Pretrain) даёт общий пример. Команда из [карточки SO101-30](https://huggingface.co/coltonhabr/VLA-JEPA-SO101-30) вызывает оценку. На нашем узле проверен LeRobot 0.7.0. В нём аргумент `--wandb.enable` из карточки не распознаётся, логирование управляется через [Trackio](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/configs/train.py).

Из корня проекта эта команда подготавливает недостающие локальные профили и повторяет проверку на CPU. Она не вызывает `train`, не создаёт оптимизатор, не управляет роботом и не публикует данные.

```bash
cd ~/VLA_project
bash models/vla-jepa/setup.sh native
```

[Проверка](prepare_native.py) использует штатные `make_dataset`, `make_policy`, `make_pre_post_processors` и обработку батча из `lerobot_train`. Для обеих инициализаций проверено открытие [LeRobotDataset v3](../../instructions_for_agents/BLUE_TRAINING.md), чтение одного батча из исходных ID 12 и 540, возврат абсолютных меток после нормализации, состояние [2,1,6], выход [2,7,6] на CPU. При включённой world model сборка данных возвращает последовательность из восьми состояний, в политику поступает только первое. Для инференса передаются только текущие изображения, состояние и задача. Градиенты, VRAM, скорость и успешность на новых сценах ещё не проверены.

Для будущего запуска после согласования GPU использовать среду `$base/vla-jepa/venv` и FFmpeg из [инструкции](../../instructions_for_agents/BLUE_TRAINING.md#проверка-готовности). Пример ниже **только собирает массив аргументов**, ничего не запускает. Задать новый выходной каталог на NFS, устройство, бюджет и параметры оптимизации отдельно. Разбор этих аргументов проверен на CPU с обеими инициализациями.

```bash
base=$(dirname "$(realpath -e storage)")
variant=pretrain  # либо so101
init="$base/storage/runtime/vla-jepa/blue-so101-v1/$variant"
map=$(python3 -B -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["rename_map"]))' "$init/source.json")
args=(
  "--policy.path=$init"
  "--dataset.root=$base/storage/data/blue-so101-v1/lerobot/train"
  --dataset.repo_id=local/blue-train --dataset.video_backend=torchcodec
  --dataset.use_imagenet_stats=false "--rename_map=$map" --seed=61400
  --policy.push_to_hub=false --save_checkpoint_to_hub=false --trackio.enable=false
)
```

- В профиле находятся конфиг для 6D, заново сохранённые процессоры с нашей статистикой, `source.json` и ссылка на исходные веса NFS. Это инициализации для дообучения. У Pretrain при загрузке ожидаются четыре переинициализированных тензора и четыре старых ключа предиктора, перечисленные ниже. У SO101-30 все веса подходят. При других предупреждениях о ключах остановиться и сверить ревизию.
- Полностью передать `rename_map` из профиля. Верхняя камера у нас называется `front`, у автора SO101-30 — `top`. Нужны также две записи для `observation.images.front_is_pad` и `observation.images.wrist_is_pad`. Без них локальный [ImagePrepProcessorStep](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/vla_jepa/processor_vla_jepa.py#L62-L75) попытался прочитать двумерную маску как изображение и упал с `IndexError`. Переименование переносит флаги в служебные поля. Проверено совпадение обеих масок и `action_is_pad` с исходным батчем.
- Эти два профиля сохраняют разные режимы заморозки Qwen и world model. При изменении режима проверить состав весов и окна ещё раз. Стандартный sampler LeRobot не включает дополнительную выборку моментов отпускания. Сравнение на одинаковом режиме и проверка качества описаны ниже.

### Проверено 19 декабря 2026 года

- Python 3.12.3, LeRobot 0.7.0, PyTorch 2.9.1 (сборка CUDA 12.8), torchvision 0.24.1, Transformers 5.22.2, Diffusers 0.39.0, Accelerate 1.16.0. Сверены зависимости и импорт `lerobot_train`. Полные версии 108 пакетов в `vla-jepa/env.lock` на NFS. Стандартных системных FFmpeg не было. Только в процессе проверки `setup.sh` задаёт пути к общим библиотекам FFmpeg 7 из PyAV 15.1.0. На CPU TorchCodec 0.9.1 и PyAV прочитали обе камеры.
- В `logs/probe3.log` на NFS проверены обе политики в eval. Взяты синие кадры из train, эпизод 12, начало окна отпускания 309. Обе вернули конечные тензоры [1, 7, 6]. Текст и две разные камеры подтверждены, форма входа состояния [1, 1, 6]. Проверено восстановление команд закрытия и раскрытия до и после сохранения процессоров. Ветка world model загружена только для Pretrain, проверена форма входа [1, 2, 8, 3, 224, 224]. Её loss и градиенты не считались.
- В старом Pretrain четыре лишних тензора. [LeRobot 0.7.0](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/vla_jepa/world_model.py#L367-L372) убрал неиспользуемый `video_predictor.state_encoder` и создаёт `extrinsics_encoder` только для внешней калибровки. При загрузке исключены только их weight и bias. Для адаптации 7/8 → 6/6 с seed 61400 заново инициализированы ровно `action_decoder.layer2.{weight,bias}`, `action_encoder.layer1.weight`, `state_encoder.layer1.weight` внутри `model.action_model`. Остальные параметры загружены строго. SO101-30 принят со строгой проверкой без переинициализации. Исходные веса сохранены без изменений.
- Результат подтверждает работоспособность пути инференса. Качество на задаче, скорость GPU и способность отпускать кубик ещё не оценены. Команды не исполнять на роботе. На этом этапе проверки CPU шага оптимизатора не было.
- Для чтения батчей на node207-28 достаточно копии на NFS. SSHFS требуется только для исходников на mark-pc. Подключение белых экспортов отдельно.

### Как повторить

Обычная проверка из корня проекта использует [зафиксированные данные на NFS](../../instructions_for_agents/BLUE_TRAINING.md). Работает на CPU при отключённой сети Hub, не обновляет веса и ничего не отправляет роботу.

```bash
cd ~/VLA_project
data=storage/data/blue-so101-v1
bash models/vla-jepa/setup.sh check "$data/inputs" --manifest "$data/manifest.json" --episode 540
```

[Проверка](check.py) читает статистику по 800 эпизодам train. [Адаптер](blue_input.py) сверяет источники, хеш каждого выбранного файла и PTS обеих камер. Вход для предсказания ограничен текущими изображениями, состоянием и заданием. Целевые команды нужны для проверки нормализации, восемь кадров подаются только в проверку формы входов world model. `--processors-only` пропускает загрузку весов. `--model pretrain` и `--model so101` выбирают один вариант. Режим `--preview` предназначен только для исходного каталога на mark-pc с файлами публикации. Для тренера использовать профиль `jepa` или `jepa-wm` в зависимости от выбранной цели обучения.

Для воспроизведения установки на этом узле предусмотрены [setup.sh](setup.sh), [список пакетов](requirements.txt) и [загрузка закреплённых ревизий](download.py). Сначала проверить свободное место и права NFS. Установщик использует pip из соседней среды π₀.₅ только для получения изолированного uv на NFS. Повторный запуск download сверяет имеющиеся файлы и продолжает незаконченные. Загрузка идёт по публичному HTTPS без токена.

```bash
root=$(dirname "$(realpath -e storage)")
findmnt -T "$root"
df -h "$root"
bash models/vla-jepa/setup.sh install
bash models/vla-jepa/setup.sh download
```

## Проверенные исходники на 19.12.2026

| Свойство | [lerobot/VLA-JEPA-Pretrain](https://huggingface.co/lerobot/VLA-JEPA-Pretrain) | [coltonhabr/VLA-JEPA-SO101-30](https://huggingface.co/coltonhabr/VLA-JEPA-SO101-30) |
|---|---|---|
| Проверенная ревизия конфигурации | [e946c3e5b538d760f4b4ff239d1b1c12090c041d](https://huggingface.co/lerobot/VLA-JEPA-Pretrain/blob/e946c3e5b538d760f4b4ff239d1b1c12090c041d/config.json) | [d0a69fbb44d506387d4414919d051d23eb0f564c](https://huggingface.co/coltonhabr/VLA-JEPA-SO101-30/blob/d0a69fbb44d506387d4414919d051d23eb0f564c/config.json) |
| Предыстория | [DROID, две внешние камеры](https://huggingface.co/docs/lerobot/en/vla_jepa) | Дообучение из Pretrain. По карточке 30 телеопераций, 5000 шагов, чёрный кубик и зелёный контур |
| action_dim / state_dim | 7 / 8 | 6 / 6 |
| freeze_qwen / enable_world_model | false / true | true / false |
| repeated_diffusion_steps | 8 | 1 |

Обе конфигурации задают 7 команд и 7 шагов исполнения, 8 кадров для ветки world model, `STATE=MEAN_STD`, `ACTION=MIN_MAX`. Обе ревизии скачаны вместе с процессорами. При адаптации к нашему роботу процессоры пересобираем на своей статистике. Число 30 в имени второго варианта относится к демонстрациям. Другая камера, шкалы и цвет ограничивают переносимость.

## Настройки и проверки перед пилотом

1. **Изолированное окружение.** [LeRobot v0.7.0](https://github.com/huggingface/lerobot/releases/tag/v0.7.0) с extra `vla_jepa`, зависимостями training и dataset. На node207-28 отдельно от π₀.₅ 0.4.4. Сначала сверить доступность зависимостей, место NFS, лицензии и ревизии бэкбонов. Установка и загрузка весов оператором. Зафиксировать lock, хеши, версию Transformers и режим RoPE. Для предиктора Pretrain в проверке выбран `world_model_rope_legacy=true`. Ревизия доступна с июля, до [исправления LeRobot от 22 октября](https://github.com/huggingface/lerobot/pull/4835). Это гипотеза совместимости. Перед использованием JEPA-loss сравнить оба режима на отложенных окнах. У SO101-30 предиктор отключён.
2. **Входы.** Обе карточки используют `observation.images.exterior_1_left` и `observation.images.exterior_2_left`. Явно назначить front → exterior_1_left, wrist → exterior_2_left в обучении и инференсе. Это наш выбор ракурсов. Передать RGB 224 × 224 с идентичным преобразованием на двух путях. Проверить уникальность двух потоков. Подать синий текст без замены шаблонной фразой. Оба исходных `input_features` и сохранённые нормализаторы не перечисляют state. Передать метаданные нового набора, проверить фактический `observation.state` [B,6] и вход state encoder [B,1,6]. [Код обработки признаков](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L186-L220).
3. **Слои.** Из Pretrain установить признакам размер 6/6. Разрешить несовпадение формы только в `model.action_model.action_encoder`, `model.action_model.action_decoder` и `model.action_model.state_encoder` через `reinit_modules`. Логировать реально пропущенные тензоры. В SO101-30 очистить унаследованный список разрешений, сохранить совместимые шестимерные слои, проверить отчёт о загрузке. Не заглушать произвольные missing/unexpected keys. При разном составе world model отдельно перечислить отсутствующие или отброшенные модули.
4. **Захват.** В обоих JSON `gripper_dim=6` и включены обе бинаризации. Для SO-101 имя `gripper.pos`, индекс **5**. В 0.7.0 разрешённый по именам индекс может перекрывать значение конфига. Явно указать индекс и имена, проверить `resolved_gripper_dim == 5`. Для непрерывных команд установить `pre_snap_gripper_action=false`, `binarize_gripper_action=false`. Пересобрать оба процессора на train-статистиках нового манифеста. В сохранённых postprocessor есть шаги snap и binarize, одного изменения полей конфига недостаточно. Проверить прямой и обратный проход на закрытии, промежуточных значениях и раскрытии после save/reload. [Процессоры](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/vla_jepa/processor_vla_jepa.py).
5. **Сравнение.** Дополнительный контроль вне основного сравнения для двух инициализаций — обучать голову при `freeze_qwen=true`, `enable_world_model=false`, одинаковых repeated_diffusion_steps, batch, seed, LR, scheduler и числе окон. Проверить градиенты головы, усвоение короткого поднабора, H=7 и отклик на перестановку камер. У этого контроля нет JEPA-loss. Для обучения с world model взять Pretrain, разморозить Qwen и включить предиктор. Сравнить с тем же размороженным Qwen при выключенном предикторе. В [конфигурации 0.7.0](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/vla_jepa/configuration_vla_jepa.py#L148-L150) заморозка Qwen отключает world model. Не объявлять различие двух исходных checkpoint эффектом JEPA.
6. **Время и оценка.** При активной world model проверить `observation_delta_indices` и маски на краях, две камеры × 8 кадров, будущие кадры только в ветке предсказания при обучении. Проверить режим causal context и отсутствие утечки в action на фиксированном шуме. Логировать action_loss и wm_loss отдельно. В [инференсе](https://github.com/huggingface/lerobot/blob/v0.7.0/src/lerobot/policies/vla_jepa/modeling_vla_jepa.py) проверить фактический тип выхода, 7×6 абсолютных команд после постобработки, сброс очереди на reset. На 30 Гц блок 7 занимает 233 мс. Замерить p50/p95 задержки полной цепочки на целевом железе.

В серии blue-base-01 на GPU 6 пройдены forward, обратный проход и восстановление контрольного тензора с состоянием AdamW. После 14-й эпохи подтверждено возобновление с шага 5 601 на GPU 1 с теми же весами и AdamW. Результаты держать в `storage/runs/blue-so101-v1/jepa-wm/<run-id>/`. Автопубликацию отключить.
