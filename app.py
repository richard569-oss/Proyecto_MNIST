import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Ocultar advertencias de convergencia
warnings.filterwarnings("ignore", category=ConvergenceWarning)
# 1. Cargar dataset MNIST
print("Cargando dataset MNIST...")
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
X = X / 255.0  # Normalizar valores de píxeles

# 2. Dividir en entrenamiento y prueba
print("Dividiendo datos en entrenamiento y prueba...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n=== PRUEBA DE CONFIGURACIONES ===")

configuraciones = [
    (50, 10),
    (75, 15),
    (100, 20)
]

print("Capas\tIteraciones\tNeuronas\tPrecisión")

for neuronas, iteraciones in configuraciones:

    modelo = MLPClassifier(
        hidden_layer_sizes=(neuronas,),
        max_iter=iteraciones,
        solver='sgd',
        learning_rate_init=0.1,
        random_state=1
    )

    modelo.fit(X_train, y_train)

    y_pred = modelo.predict(X_test)

    precision = accuracy_score(y_test, y_pred)

    print(f"1\t{iteraciones}\t\t{neuronas}\t\t{precision:.4f}")

# 3. Crear red neuronal
print("Creando modelo de red neuronal...")
clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=20, solver='sgd',
                    learning_rate_init=0.1, random_state=1, verbose=True)

# 4. Entrenar
print("Entrenando modelo...")
clf.fit(X_train, y_train)

# 5. Evaluar
print("Evaluando modelo...")
y_pred = clf.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print("Precisión del modelo:", precision)

# 6. Mostrar matriz de confusión
cm = confusion_matrix(y_test, y_pred)
print("Matriz de confusión:\n", cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Matriz de Confusión - MNIST")
plt.show()

# 7. Graficar algunos dígitos mal clasificados
print("Mostrando ejemplos de dígitos mal clasificados...")
misclassified = X_test[y_test != y_pred]
misclassified_labels = y_pred[y_test != y_pred]

for i in range(5):  # mostrar 5 ejemplos
    plt.imshow(misclassified[i].reshape(28, 28), cmap='gray')
    plt.title(f"Predicho: {misclassified_labels[i]}")
    plt.axis('off')
    plt.show()

# 8. Ejemplo de consulta: predicción de un dígito nuevo
print("=== CONSULTA DE PREDICCIÓN ===")

index = 7  # cambia este número para probar diferentes imágenes
imagen = X_test[index].reshape(28, 28)
etiqueta_real = y_test[index]

plt.imshow(imagen, cmap="gray")
plt.title(f"Dígito real: {etiqueta_real}")
plt.axis("off")
plt.show()

prediccion = clf.predict([X_test[index]])
print("Predicción del modelo:", prediccion[0])

