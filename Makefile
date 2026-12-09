.PHONY: mlflow mlflow-stop

MLFLOW_URL = http://127.0.0.1:5000

mlflow:
	@if curl -sf $(MLFLOW_URL)/health > /dev/null; then \
	    echo "MLflow tourne déjà sur $(MLFLOW_URL)"; \
	else \
	    nohup mlflow server --backend-store-uri sqlite:///mlflow.db \
	        --host 0.0.0.0 --port 5000 > mlflow.log 2>&1 & \
	    sleep 8; \
	    curl -sf $(MLFLOW_URL)/health && echo " MLflow démarré sur $(MLFLOW_URL)"; \
	fi

mlflow-stop:
	-@pkill -f "[m]lflow server"
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
	    curl -sf $(MLFLOW_URL)/health > /dev/null || break; \
	    sleep 1; \
	done; \
	if curl -sf $(MLFLOW_URL)/health > /dev/null; then \
	    pkill -9 -f "[m]lflow server"; echo "MLflow arrêté (forcé)"; \
	else \
	    echo "MLflow arrêté"; \
	fi
