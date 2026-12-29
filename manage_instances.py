
"""Resume a paused Neo4j AuraDB instance."""

import logging
import os
import sys

import requests
from requests.auth import HTTPBasicAuth

BASE_URL = "https://api.neo4j.io"
TIMEOUT = 45

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def get_access_token():
    response = requests.post(
        f"{BASE_URL}/oauth/token",
        auth=HTTPBasicAuth(
            os.environ["CLIENT_ID"],
            os.environ["CLIENT_PWD"],
        ),
        data={"grant_type": "client_credentials"},
        headers={
            "Content-Type": "application/x-www-form-urlencoded"
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def get_instances(token):
    response = requests.get(
        f"{BASE_URL}/v1/instances",
        headers={"Authorization": f"Bearer {token}"},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["data"]


def resume_instance(token, instance_id):
    response = requests.post(
        f"{BASE_URL}/v1/instances/{instance_id}/resume",
        headers={"Authorization": f"Bearer {token}"},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    logger.info("Resume request accepted for instance %s.", instance_id)


def main():
    instance_name = os.getenv("INSTANCE_NAME", "self-rag")

    try:
        token = get_access_token()
        logger.info("Aura API authentication successful.")

        instances = get_instances(token)

        target = next(
            (
                item for item in instances
                if item.get("name", "").casefold()
                == instance_name.casefold()
            ),
            None,
        )

        if target is None:
            logger.error("Instance '%s' not found.", instance_name)
            logger.info(
                "Available instances: %s",
                [item.get("name") for item in instances],
            )
            sys.exit(1)

        instance_id = target["id"]
        status = target.get("status", "").lower()

        logger.info("Target instance: %s", instance_name)
        logger.info("Current status: %s", status)

        if status == "paused":
            resume_instance(token, instance_id)
        elif status == "running":
            logger.info("Instance already running. No action needed.")
        else:
            logger.info(
                "Instance is currently '%s'. No action taken.",
                status,
            )

    except (requests.RequestException, KeyError, ValueError):
        logger.exception("Neo4j Aura automation failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
