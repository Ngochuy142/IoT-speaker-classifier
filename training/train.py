from utils import *
from variable import *

epochs = 100
batch_size = 64
callbacks = myCallback()

model = create_model(x_train.shape[1:], num_classes=4)
history = model.fit(
    x_train, y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_data=(x_valid, y_valid),
    callbacks=[callbacks]
)

print("\n\n=================================================\n")
print(f"Evaluating the model using {len(x_test)} samples...")
loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
print(f"Loss: {loss:.4f}")
print(f"Accuracy: {accuracy*100:.2f}%")

print("\nSaving model as model.h5 ...")
model.save('model.h5')
print("✅ Model saved successfully!")
