# Modelo de dengue SIR — 6 grupos etarios + vector mosquito

Modelo epidemiológico compartimental para dengue con transmisión mediada por *Aedes aegypti*, seis grupos etarios, mortalidad diferencial y campaña puntual de vacunación.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://githubtocolab.com/iceresa/dengue-model/blob/main/dengue_sir.ipynb)

---

## Estructura del modelo

### Grupos humanos

Seis grupos etarios con dinámica SIR independiente:

| Grupo | Rango |
|-------|-------|
| G1 | 0–3 años |
| G2 | 3–15 años |
| G3 | 15–25 años |
| G4 | 25–60 años |
| G5 | 60–70 años |
| G6 | 70–90 años |

### Vector

Mosquito *Aedes aegypti* con dinámica SI y población constante $N_m$.

---

## Ecuaciones del modelo

### Humanos — para cada grupo $g \in \{G1, \dots, G6\}$

$$\frac{dS_g}{dt} = -\alpha_g \frac{S_g \, I_v}{N_m} - \mu_g S_g$$

$$\frac{dI_g}{dt} = +\alpha_g \frac{S_g \, I_v}{N_m} - \gamma_g I_g - \mu_g I_g - \omega_g I_g$$

$$\frac{dR_g}{dt} = +\gamma_g I_g - \mu_g R_g$$

### Mosquitos

$$\frac{dI_v}{dt} = (N_m - I_v) \sum_g \delta_g \frac{I_g}{N_g} - \mu_v I_v$$

### Mortalidad acumulada

$$\frac{dM_g}{dt} = \mu_g (S_g + I_g + R_g) + \omega_g I_g$$

---

## Parámetros

| Símbolo | Descripción |
|---------|-------------|
| $\alpha_g$ | Tasa de picadura infectante (mosquito → humano grupo $g$) |
| $\delta_g$ | Tasa de picadura que infecta al mosquito (humano $g$ → mosquito) |
| $\gamma_g$ | Tasa de recuperación del grupo $g$ |
| $\mu_g$ | Mortalidad natural del grupo $g$ |
| $\omega_g$ | Mortalidad por dengue del grupo $g$ |
| $\mu_v$ | Mortalidad natural del mosquito |
| $N_m$ | Población total de mosquitos (constante) |

### Valores por defecto

| Grupo | $\alpha_g$ | $\delta_g$ | $\gamma_g$ | $\mu_g$ | $\omega_g$ |
|-------|-----------|-----------|-----------|--------|-----------|
| 0–3   | 0.10 | 0.08 | 0.04 | 0.0003 | 0.0050 |
| 3–15  | 0.25 | 0.20 | 0.06 | 0.0001 | 0.0005 |
| 15–25 | 0.35 | 0.30 | 0.07 | 0.0001 | 0.0003 |
| 25–60 | 0.40 | 0.35 | 0.07 | 0.0002 | 0.0008 |
| 60–70 | 0.20 | 0.15 | 0.05 | 0.0008 | 0.0030 |
| 70–90 | 0.12 | 0.08 | 0.03 | 0.0020 | 0.0080 |

La jerarquía de exposición refleja que los adultos (25–60) y jóvenes (15–25) tienen mayor movilidad y probabilidad de contacto con el vector.

---

## Campaña de vacunación

La vacunación se modela como un **pulso puntual** en el día $t^*$: una fracción $\varphi$ de los susceptibles del grupo vacunado pasa instantáneamente a recuperados.

$$S_g(t^*) \leftarrow S_g(t^*) \cdot (1 - \varphi) \qquad R_g(t^*) \leftarrow R_g(t^*) + S_g(t^*) \cdot \varphi$$

### Escenarios comparados

| Escenario | Grupo vacunado |
|-----------|---------------|
| Sin vacuna | — |
| Vacc 0–3 | G1 |
| Vacc 3–15 | G2 |
| Vacc 15–25 | G3 |
| Vacc 25–60 | G4 |
| Vacc 60–70 | G5 |
| Vacc 70–90 | G6 |

### Métricas de efectividad

| Métrica | Qué mide |
|---------|----------|
| ↓ pico de infectados | Capacidad de aplanar la curva |
| ↓ contagios acumulados | Infecciones totales evitadas |
| ↓ muertes acumuladas | Vidas salvadas |

Estas tres métricas no siempre coinciden: vacunar el grupo de mayor transmisión (25–60) reduce más contagios, mientras que vacunar el grupo de mayor letalidad (70–90) reduce más muertes. **La ventana de oportunidad se cierra rápido** — después del día 10 la campaña casi no mueve el pico.

---

## Método numérico

Las ecuaciones se integran con **Runge-Kutta de orden 4 (RK4)** con paso $h = 0.5$ días. El estado del sistema es el vector:

$$\mathbf{y} = [S_{G1}, I_{G1}, R_{G1},\ \dots,\ S_{G6}, I_{G6}, R_{G6},\ I_v]$$

de dimensión $6 \times 3 + 1 = 19$.

---

## Archivos

| Archivo | Descripción |
|---------|-------------|
| `dengue_sir.ipynb` | Notebook para correr en Google Colab |
| `dengue_sir.py` | Script para correr localmente |
