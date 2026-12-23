# Splits de CropAndWeed (imágenes con maíz)

Generados con `python scripts/make_cnw_splits.py --seed 0`. No regenerar: estos archivos son la referencia. Imágenes incluidas: las que tienen al menos un píxel de maíz (IDs 1-6). En los esquemas por grupo, val sale de sesiones distintas a las de train.

| Esquema | Tamaños | Descripción |
|---|---|---|
| `random` | train=1285, val=276, test=275 | Aleatorio por imagen 70/15/15 (comparación con trabajos previos). |
| `random_dev500` | train=350, val=75, test=75 | Submuestra de `random` (500 imágenes) para depurar. |
| `session` | train=1290, val=278, test=268 | Sesiones completas 70/15/15: sitio y fecha de prueba no vistos. |
| `session_dev500` | train=350, val=75, test=75 | Submuestra de `session` (500 imágenes), mismo tamaño que `random_dev500`. |
| `set_exp2app` | train=828, val=79, test=929 | Entrena en parcelas experimentales (vwg), prueba en campos comerciales (ave). |
| `lighting_sunny2diffuse` | train=913, val=159, test=529 | Entrena con sol directo, prueba con luz difusa (sin sesiones mixtas). |
| `lighting_diffuse2sunny` | train=464, val=65, test=1072 | Entrena con luz difusa, prueba con sol directo (sin sesiones mixtas). |
| `session_half` | train=1290, val=278, test=139 | Control de fuga, sin fuga: train y val de `session`; test = mitad B de cada sesión de prueba. |
| `session_leak` | train=1290, val=278, test=139 | Control de fuga, con fuga: como `session_half`, pero 129 imágenes de train se cambian por la otra mitad de las sesiones de prueba (`make_leak_split.py`). |
