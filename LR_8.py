"""
Лабораторна робота №8
Тема: Ресурси Keras. TensorFlow. Навчання лінійної регресії.
Мета: Реалізувати навчання лінійної регресії засобами TensorFlow 2.x (сумісний із TF1 через compat.v1)
"""

import numpy as np
import tensorflow as tf

# ── Параметри ───────────────────────────────────────────────────────────────
n_samples   = 1000   # кількість навчальних прикладів
batch_size  = 100    # розмір міні-батчу
num_steps   = 20000  # кількість кроків навчання
display_step = 100   # крок виводу результатів
learning_rate = 0.001

# ── 1. Генерація навчальних даних ───────────────────────────────────────────
# X ~ Uniform[0, 1], y = 2·X + 1 + ε,  ε ~ N(0, 2)
np.random.seed(42)
X_data = np.random.uniform(0, 1, (n_samples, 1)).astype(np.float32)
y_data = (2 * X_data + 1 + np.random.normal(0, 2, (n_samples, 1))).astype(np.float32)

print("Перші 5 зразків X:", X_data[:5].flatten())
print("Перші 5 зразків y:", y_data[:5].flatten())

# ── 2-3. Ініціалізація параметрів моделі (tf.Variable) ─────────────────────
with tf.name_scope('linear-regression'):
    k = tf.Variable(tf.random.normal([1, 1]), name='slope')   # коефіцієнт нахилу
    b = tf.Variable(tf.zeros([1]),            name='bias')    # зміщення

# ── 4-5. Оптимізатор — SGD ──────────────────────────────────────────────────
optimizer = tf.optimizers.SGD(learning_rate=learning_rate)

# ── 6. Цикл навчання (міні-батч SGD) ────────────────────────────────────────
np.random.seed(0)   # для відтворюваності вибірки батчів

for step in range(num_steps):
    # Вибираємо випадковий міні-батч
    indices = np.random.choice(n_samples, batch_size, replace=False)
    X_batch = X_data[indices]
    y_batch = y_data[indices]

    # GradientTape: автоматичне диференціювання
    with tf.GradientTape() as tape:
        y_pred = tf.matmul(X_batch, k) + b                  # лінійна модель
        loss   = tf.reduce_sum((y_batch - y_pred) ** 2)     # MSE (сума квадратів)

    # Обчислення та застосування градієнтів
    gradients = tape.gradient(loss, [k, b])
    optimizer.apply_gradients(zip(gradients, [k, b]))

    # Вивід прогресу
    if (step + 1) % display_step == 0:
        k_val    = k.numpy()[0][0]
        b_val    = b.numpy()[0]
        loss_val = loss.numpy()
        print(f"Епоха {step+1:5d}: loss={loss_val:.5f}, k={k_val:.4f}, b={b_val:.4f}")

# ── Результат ────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"Навчена модель:  k = {k.numpy()[0][0]:.4f}  (очікується ~2.0)")
print(f"                 b = {b.numpy()[0]:.4f}   (очікується ~1.0)")
print("="*60)