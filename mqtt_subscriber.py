import paho.mqtt.client as mqtt

def on_connect(client, userdata, flags, reason_code, properties):
    print("Connected to MQTT broker:", reason_code)
    client.subscribe("causalguard/test")

def on_message(client, userdata, message):
    print("MESSAGE RECEIVED:", message.payload.decode())

client = mqtt.Client(
    callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
    client_id="causalguard_test_subscriber"
)

client.on_connect = on_connect
client.on_message = on_message

print("Connecting to MQTT broker...")
client.connect("127.0.0.1", 1883, 60)
client.loop_forever()
