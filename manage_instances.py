
"""Automatically detect and resume a paused Neo4j AuraDB instance."""

import logging
import os
import sys
import time

import requests
from requests.auth import HTTPBasicAuth

BASE_URL = "https://api.neo4j.io"
TIMEOUT = 45
POLL_INTERVAL = 30
MAX_WAIT_SECONDS = 600

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def get_access_token():
    """Authenticate with Neo4j Aura API."""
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


def get_headers(token):
    """Return authenticated API headers."""
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


def get_instances(token, tenant_id):
    """Retrieve instances belonging to the specified project."""
    response = requests.get(
        f"{BASE_URL}/v1/instances",
        params={"tenantId": tenant_id},
        headers=get_headers(token),
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    return response.json()["data"]


def get_instance_details(token, instance_id):
    """Retrieve detailed information for one instance."""
    response = requests.get(
        f"{BASE_URL}/v1/instances/{instance_id}",
        headers=get_headers(token),
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    result = response.json()
    return result.get("data", result)


def get_instance_status(token, instance_id):
    """Retrieve the current instance status."""
    details = get_instance_details(token, instance_id)

    status = details.get("status")

    if not isinstance(status, str) or not status.strip():
        raise ValueError(
            "Instance status missing from API response. "
            f"Available fields: {list(details.keys())}"
        )

    return status.strip().lower()


def resume_instance(token, instance_id):
    """Submit a resume request for a paused instance."""
    response = requests.post(
        f"{BASE_URL}/v1/instances/{instance_id}/resume",
        headers=get_headers(token),
        timeout=TIMEOUT,
    )
    response.raise_for_status()

    logger.info(
        "Resume request accepted for instance %s.",
        instance_id,
    )


def wait_until_running(token, instance_id):
    """Poll until the instance becomes running or the wait expires."""
    elapsed = 0

    while elapsed < MAX_WAIT_SECONDS:
        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL

        status = get_instance_status(token, instance_id)

        logger.info(
            "Instance status after %s seconds: %s",
            elapsed,
            status,
        )

        if status == "running":
            logger.info("Neo4j instance is now running.")
            return True

        if status in {"suspended", "loading failed"}:
            raise RuntimeError(
                f"Instance entered an unexpected state: {status}"
            )

    logger.warning(
        "Instance has not reached running state within %s seconds. "
        "The resume operation may still be in progress. "
        "The next scheduled run will check again.",
        MAX_WAIT_SECONDS,
    )

    return False


def main():
    """Find, inspect and resume the configured Neo4j instance."""
    client_id = os.getenv("CLIENT_ID")
    client_pwd = os.getenv("CLIENT_PWD")
    tenant_id = os.getenv("TENANT_ID")
    instance_name = os.getenv("INSTANCE_NAME", "self-rag")

    if not all((client_id, client_pwd, tenant_id, instance_name)):
        logger.error(
            "Missing required environment variables. "
            "Check CLIENT_ID, CLIENT_PWD, TENANT_ID and INSTANCE_NAME."
        )
        sys.exit(1)

    try:
        token = get_access_token()
        logger.info("Aura API authentication successful.")

        instances = get_instances(token, tenant_id)

        target = next(
            (
                item
                for item in instances
                if item.get("name", "").casefold()
                == instance_name.casefold()
            ),
            None,
        )

        if target is None:
            logger.error(
                "Instance '%s' not found in the configured project.",
                instance_name,
            )
            logger.info(
                "Available instances: %s",
                [item.get("name") for item in instances],
            )
            sys.exit(1)

        instance_id = target["id"]

        logger.info("Target instance: %s", instance_name)
        logger.info("Instance ID: %s", instance_id)

        status = get_instance_status(token, instance_id)

        logger.info("Current status: %s", status)

        if status == "running":
            logger.info(
                "Instance already running. No action needed."
            )

        elif status == "paused":
            resume_instance(token, instance_id)
            wait_until_running(token, instance_id)

        elif status == "resuming":
            logger.info(
                "Instance is already resuming. Monitoring its status."
            )
            wait_until_running(token, instance_id)

        else:
            logger.info(
                "Instance is in '%s' state. No resume request submitted.",
                status,
            )

    except (
        requests.RequestException,
        KeyError,
        ValueError,
        RuntimeError,
    ):
        logger.exception("Neo4j Aura automation failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
