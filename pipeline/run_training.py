"""Single entrypoint for Airflow and startup catch-up."""
import requests


def update_models():
    response = requests.post("http://trainer:8092/run", timeout=(10, 5400))
    response.raise_for_status()
    return response.json()


if __name__ == "__main__":
    print(update_models())
