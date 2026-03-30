import requests
from app_settings import settings
from pydantic import BaseModel

class RunpodCommunicationState(BaseModel):
    pass


class RunpodCommunication:
    def __init__(self) -> None:
        self.state = RunpodCommunicationState()

    def list_pod(self):
        self.runpod_url = settings.runpod_url
        response = requests.get(
            f"{settings.runpod_url}/pods", 
            headers={"Authorization": settings.runpod_key}) 
        print(response.text)

    def create_pod(self):        
        payload = {
            "allowedCudaVersions": [],
            "cloudType": "SECURE",
            "computeType": "GPU",
            "containerDiskInGb": 50,
            "countryCodes": [],
            "cpuFlavorPriority": "availability",
            "dataCenterPriority": "availability",
            "dockerEntrypoint": [],
            "dockerStartCmd": [],
            "env": {},
            "globalNetworking": False,
            "gpuCount": 1,
            "gpuTypeIds": ["NVIDIA A40"],
            "gpuTypePriority": "availability",
            "imageName": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
            "interruptible": False,
            "locked": False,
            "ports": ["8888/http", "22/tcp", "8000/http"],
            "supportPublicIp": True,
            "volumeInGb": 0,
            "volumeMountPath": "/workspace"
        }
        print(settings.runpod_key)
        headers = {
            "Authorization": f"Bearer {settings.runpod_key}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            f"{settings.runpod_url}/pods",
            json=payload, 
            headers=headers
        )
        print(response.status_code)
        print(response.content)




if __name__ == "__main__":
    runpod_communication = RunpodCommunication()
    runpod_communication.create_pod()