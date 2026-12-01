# Semilla del LDA en la ablación

## Qué afecta
Solo el paso **códigos de 30 días → probabilidades de tópico → carga**.
No cambia los códigos del VQ-VAE, ni el corte de la alarma (1,0596…), ni el bootstrap por paciente.

## Por qué variaba phone only frente a app only
Son la misma máscara (`app_usage_total`). Los códigos coincidían.
Gensim, en cada `get_document_topics`, arranca la inferencia con un `gamma` aleatorio.
Dos pasadas del mismo bloque daban cargas distintas en el ~10⁻⁶ y el AUROC pasaba de 0,463 a 0,460.
Con el corte fijo, sensibilidad y especificidad no cambiaban (0,400 / 0,507).

## Qué se ha hecho
- Semilla de inferencia `LDA_INFER_SEED = 20261103` (la de las refits de val_2; el modelo publicado no guarda una semilla de inferencia aparte).
- Antes de cada ventana se fija `random_state` con esa semilla mezclada con la tupla de códigos, y se cachea.
- Misma ventana de códigos ⇒ mismos tópicos ⇒ misma carga.
- Se regeneraron landmarks, `performance_by_scenario.csv`, stepwise, informe y auditoría.

## Resultado
`only_app` y `only_group_phone` coinciden en las 1013 decisiones (carga, alarma, AUROC 0,460).
Igual `drop_app_usage_total` y `drop_group_phone`.
La fila de referencia del informe sigue siendo la alarma congelada (AUROC 0,702; 137/18/471/387).
