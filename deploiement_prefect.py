from datetime import timedelta

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import all_flow, code_flow, evaluate_flow, train_flow


def main():
    # Pipeline complet : chaque nuit à 2 h (heure de Tunis)
    all_deploy = all_flow.to_deployment(
        name="ml-pipeline-all",
        schedule=CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis"),
        tags=["full-pipeline", "tunis-2h", "mlops"],
    )

    # Réentraînement : chaque lundi à 3 h (heure de Tunis)
    train_deploy = train_flow.to_deployment(
        name="ml-pipeline-train",
        schedule=CronSchedule(cron="0 3 * * 1", timezone="Africa/Tunis"),
        tags=["training", "monday-3h", "mlops"],
    )

    # Prédiction / Évaluation : toutes les heures
    evaluate_deploy = evaluate_flow.to_deployment(
        name="ml-pipeline-evaluate",
        interval=timedelta(hours=1),
        tags=["prediction", "evaluation", "hourly", "mlops"],
    )

    # Vérification du code : lancement manuel uniquement (bouton Run / prefect deployment run)
    code_deploy = code_flow.to_deployment(
        name="ml-pipeline-code",
        tags=["quality", "manual-only", "mlops"],
    )

    serve(all_deploy, train_deploy, evaluate_deploy, code_deploy)


if __name__ == "__main__":
    main()
