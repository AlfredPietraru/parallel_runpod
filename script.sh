wget --continue https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz
tar -xzf imagenette2-160.tgz
python3 -m venv venv
source venv/bin/activate
pip3 install -r requirements.txt 
python3 neural_network_pipeline.py
