import json
import tkinter as tk
from tkinter import ttk
import winsound
import paho.mqtt.client as mqtt

BROKER = "127.0.0.1"
PORT = 1883

ALERT_TOPIC = "causalguard/alerts"
STATUS_TOPIC = "causalguard/device/status"
CONTROL_TOPIC = "causalguard/device/control"

root = tk.Tk()
root.title("CAUSALGUARD-EDGE | Simulated ESP32")
root.geometry("650x520")
root.configure(bg="#101827")

connected = False

def publish_status(state):
    payload = {
        "device": "SIMULATED_ESP32",
        "status": state,
        "device_type": "PYTHON_SIMULATOR"
    }
    client.publish(STATUS_TOPIC, json.dumps(payload), qos=1, retain=True)

def set_led(active):
    colors = {
        "GREEN": "#00e676" if active == "GREEN" else "#263746",
        "YELLOW": "#ffca28" if active == "YELLOW" else "#263746",
        "RED": "#ff1744" if active == "RED" else "#263746"
    }

    green_led.itemconfig("led", fill=colors["GREEN"])
    yellow_led.itemconfig("led", fill=colors["YELLOW"])
    red_led.itemconfig("led", fill=colors["RED"])

def show_alert(payload):
    try:
        risk = str(payload.get("risk_level", "LOW")).upper()
        score = payload.get("risk_score", "N/A")
        source = payload.get("source", "UNKNOWN")
        event_id = payload.get("event_id", "UNKNOWN")

        if risk == "HIGH":
            led = "RED"
            message = "HIGH RISK - ALERT!"
            winsound.Beep(1200, 400)
        elif risk == "MEDIUM":
            led = "YELLOW"
            message = "MEDIUM RISK - CAUTION"
        else:
            led = "GREEN"
            message = "LOW RISK - NORMAL"

        set_led(led)
        risk_label.config(text=message)
        event_label.config(text=f"Event ID: {event_id}")
        score_label.config(text=f"Risk score: {score}")
        source_label.config(text=f"Source: {source}")

    except Exception as error:
        risk_label.config(text=f"Alert error: {error}")

def on_connect(client, userdata, flags, reason_code, properties):
    global connected
    connected = (reason_code == 0)

    root.after(0, connection_label.config,
               {"text": "CONNECTED" if connected else "CONNECTION FAILED",
                "fg": "#00e676" if connected else "#ff1744"})

    if connected:
        client.subscribe(ALERT_TOPIC)
        client.subscribe(CONTROL_TOPIC)
        publish_status("online")

def on_message(client, userdata, message):
    try:
        payload = json.loads(message.payload.decode())

        if message.topic == ALERT_TOPIC:
            root.after(0, show_alert, payload)

        elif message.topic == CONTROL_TOPIC:
            command = payload.get("command", "").upper()
            if command == "RESET":
                root.after(0, reset_display)

    except Exception as error:
        print("Message processing error:", error)

def reset_display():
    set_led("GREEN")
    risk_label.config(text="SYSTEM NORMAL")
    event_label.config(text="Event ID: --")
    score_label.config(text="Risk score: --")
    source_label.config(text="Source: --")

def heartbeat():
    if connected:
        publish_status("online")
    root.after(5000, heartbeat)

def close_app():
    try:
        publish_status("offline")
        client.disconnect()
        client.loop_stop()
    except Exception:
        pass
    root.destroy()

# Interface
tk.Label(
    root, text="CAUSALGUARD-EDGE",
    font=("Segoe UI", 22, "bold"),
    bg="#101827", fg="#00d9ff"
).pack(pady=(20, 4))

tk.Label(
    root, text="SIMULATED ESP32 CONTROL UNIT",
    font=("Segoe UI", 11),
    bg="#101827", fg="#a9b8cc"
).pack(pady=(0, 18))

connection_label = tk.Label(
    root, text="CONNECTING...",
    font=("Segoe UI", 12, "bold"),
    bg="#101827", fg="#ffca28"
)
connection_label.pack(pady=5)

led_frame = tk.Frame(root, bg="#101827")
led_frame.pack(pady=20)

def make_led(parent, name):
    frame = tk.Frame(parent, bg="#101827", padx=22)
    frame.pack(side="left")

    canvas = tk.Canvas(
        frame,
        width=75,
        height=65,
        bg="#101827",
        highlightthickness=0
    )
    canvas.pack()

    canvas.create_oval(
        15, 5, 60, 50,
        fill="#263746",
        outline="#263746",
        tags="led"
    )

    tk.Label(
        frame,
        text=name,
        font=("Segoe UI", 11, "bold"),
        bg="#101827",
        fg="white"
    ).pack()

    return canvas



green_led = make_led(led_frame, "GREEN")
yellow_led = make_led(led_frame, "YELLOW")
red_led = make_led(led_frame, "RED")

risk_label = tk.Label(
    root, text="WAITING FOR ALERTS",
    font=("Segoe UI", 17, "bold"),
    bg="#101827", fg="white"
)
risk_label.pack(pady=15)

event_label = tk.Label(
    root, text="Event ID: --",
    bg="#101827", fg="#d5e1ef"
)
event_label.pack(pady=4)

score_label = tk.Label(
    root, text="Risk score: --",
    bg="#101827", fg="#d5e1ef"
)
score_label.pack(pady=4)

source_label = tk.Label(
    root, text="Source: --",
    bg="#101827", fg="#d5e1ef"
)
source_label.pack(pady=4)

tk.Button(
    root, text="RESET INDICATORS",
    command=reset_display,
    bg="#087e8b", fg="white",
    font=("Segoe UI", 10, "bold"),
    relief="flat", padx=18, pady=9
).pack(pady=22)

tk.Label(
    root,
    text="MQTT: localhost:1883 | Topic: causalguard/alerts",
    font=("Segoe UI", 9),
    bg="#101827", fg="#71869e"
).pack(side="bottom", pady=14)

client = mqtt.Client(
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    client_id="causalguard_simulated_esp32"
)

client.on_connect = on_connect
client.on_message = on_message

root.protocol("WM_DELETE_WINDOW", close_app)

try:
    client.connect(BROKER, PORT, 60)
    client.loop_start()
    root.after(5000, heartbeat)
    root.mainloop()

except Exception as error:
    print("Could not connect to MQTT broker:", error)
    root.destroy()
