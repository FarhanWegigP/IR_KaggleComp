cd /root/IR_KaggleComp
until [ -f output/logs/v8_sweep.done ]; do sleep 20; done
.venv/bin/python v4_exp.py --exp v8f2a --blocks ease,nwb --models xgbbin,xgb --cutdecay 0.5 --note "F2 bobot cut" > output/logs/v8f2a.log 2>&1
.venv/bin/python v4_exp.py --exp v8f2b --blocks ease,nwb --models xgbbin --daywt 1.0 --note "F2 bobot hari beli" > output/logs/v8f2b.log 2>&1
.venv/bin/python v4_exp.py --exp v8f2c --blocks ease,nwb --models xgbbin --cutdecay 0.5 --daywt 1.0 --note "F2 keduanya" > output/logs/v8f2c.log 2>&1
touch output/logs/v8_f2.done
