# Security

This is offline research code on seeded synthetic data. It opens no
sockets, reads no credentials, and places no orders. The realistic
risk surface is small: malformed input files fed to the scripts, and
dependency issues in numpy/scipy.

If you find a way to make the estimators silently return wrong risk
numbers on plausible input — NaN VaR accepted without complaint,
that kind of thing — email ahmedkhubaibss34@gmail.com. Silent wrong
numbers are the failure mode I care about here; a crash is fine.
