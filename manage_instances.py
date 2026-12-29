"""Automatically resume a paused Neo4j AuraDB instance."""

import logging
import os
import sys
import time

import requests
from requests.auth import HTTPBasicAuth

BASE_URL = "https://api.neo4j.io"
TIMEOUT = 30

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def get_access_token(client_id, client_secret):
    response = requests.post(
        f"{BASE_URL}/oauth/token",
        auth=HTTPBasicAuth(client_id, client_secret),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={"grant_type": "client_credentials"},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["access_token"]


def get_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


def get_instances(token, tenant_id):
    response = requests.get(
        f"{BASE_URL}/v1/instances",
        params={"tenantId": tenant_id},
        headers=get_headers(token),
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["data"]


def resume_instance(token, instance_id):
    response = requests.post(
        f"{BASE_URL}/v1/instances/{instance_id}/resume",
        headers=get_headers(token),
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    logger.info("Resume request submitted successfully.")


def main():
    client_id = os.getenv("CLIENT_ID")
    client_secret = os.getenv("CLIENT_PWD")
    tenant_id = os.getenv("TENANT_ID")
    instance_name = os.getenv("INSTANCE_NAME")

    if not all((client_id, client_secret, tenant_id, instance_name)):
        logger.error("One or more required environment variables are missing.")
        sys.exit(1)

    try:
        token = get_access_token(client_id, client_secret)
        logger.info("Aura API authentication successful.")

        instances = get_instances(token, tenant_id)

        target = next(
            (
                instance
                for instance in instances
                if instance.get("name") == instance_name
            ),
            None,
        )

        if target is None:
            logger.error("Target instance '%s' was not found.", instance_name)
            logger.info(
                "Available instances: %s",
                [item.get("name") for item in instances],
            )
            sys.exit(1)

        instance_id = target["id"]
        status = target.get("status", "").lower()

        logger.info("Instance: %s", instance_name)
        logger.info("Current status: %s", status)

        if status == "paused":
            resume_instance(token, instance_id)
        elif status == "running":
            logger.info("Instance is already running. No action needed.")
        else:
            logger.info(
                "Instance is in '%s' state. No resume request submitted.",
                status,
            )

    except requests.RequestException:
        logger.exception("Neo4j Aura API request failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
