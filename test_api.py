import requests

def call():
    print('predict', requests.post('http://127.0.0.1:5000/predict', json={'latitude':28.6139,'longitude':77.2090}).json())
    print('seasonal', requests.post('http://127.0.0.1:5000/seasonal-data', json={'latitude':28.6139,'longitude':77.2090}).json())
    print('gen', requests.post('http://127.0.0.1:5000/generation-estimate', json={'latitude':28.6139,'longitude':77.2090,'solar_panels':10,'wind_turbines':2}).json())

if __name__ == '__main__':
    call()