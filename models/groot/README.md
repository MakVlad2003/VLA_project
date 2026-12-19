# NVIDIA Isaac GR00T · Игорь

Версию GR00T и реализацию нужно зафиксировать перед запуском. Рабочий кандидат — [nvidia/GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B). В руководстве LeRobot для этого варианта есть пример адаптации к SO-101 с `embodiment_tag=new_embodiment`. [Руководство GR00T](https://huggingface.co/docs/lerobot/en/groot#training)

Возьмите [общее разбиение](../../code/real_split.json) и проверьте преобразование камер, состояния и целевых позиций SO-101. Если выбраны относительные действия, зафиксируйте перечень преобразуемых суставов, пересчитайте статистики на train в этом представлении и проверьте обратное преобразование при инференсе.

Артефакты первого запуска — `storage/runs/groot/real-only/<run-id>/`. [Общий порядок работы](../../instructions_for_agents/MODELS.md)
