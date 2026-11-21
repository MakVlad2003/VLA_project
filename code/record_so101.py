from lerobot.scripts import lerobot_record
from lerobot.utils.keyboard_input import create_key_listener

def keyboard_controls():
    events = {
        "exit_early": False,
        "rerecord_episode": False,
        "stop_recording": False,
    }

    def on_key(key):
        key = key.lower()

        if key in ("space", "right", "n"):
            print("\n[SPACE] Завершение эпизода")
            events["exit_early"] = True

        elif key in ("r", "left"):
            print("\n[R] Перезапись эпизода")
            events["rerecord_episode"] = True
            events["exit_early"] = True

        elif key in ("q", "esc"):
            print("\n[Q] Завершение записи")
            events["stop_recording"] = True
            events["exit_early"] = True

    listener = create_key_listener(
        on_key,
        controls_help="Space=next, R=retry, Q=quit",
    )
    return listener, events

lerobot_record.init_keyboard_listener = keyboard_controls

if __name__ == "__main__":
    lerobot_record.main()
