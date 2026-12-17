# Multi-vector attack detection: project documentation

**Project:** Detecting and Mitigating Concurrent Cyber Attacks in a Virtualized Cloud Testbed\
**Team:** Md Inzamam ul Hoque (ID 0112230391)\
**Source:** project presentation; sections marked *(added)* are implementation choices not found in the slides.

## Problem

Cloud services are exposed to the internet and share resources across tenants, so one attack can affect many users. Attacks also come in combinations: a DDoS flood can distract defenders while brute force or a web attack runs. Detectors usually assume one attack at a time.

**Goal:** detect concurrent DDoS, brute force and web attacks as a multi-label problem, and use the detector as a cloud protection layer whose effect is tested in an automated lab.

## Background

- DoS, account hijacking and insecure interfaces are top cloud threats.
- Prior work includes cloud IDS surveys, DDoS defense surveys, and machine and deep learning IDS reviews.
- Multi-label learning lets one sample carry several labels.
- CIC-IDS and UNSW-NB15 are widely used; label and flow errors have been found in CIC data.
- **Research gap:** in the work reviewed, concurrent attacks and single-to-combined generalization are rarely studied.

## Attack types

| Attack | Cloud threat | Traffic pattern | Response |
| --- | --- | --- | --- |
| DDoS | Service unavailability | Huge volume, many sources | Rate limiting |
| Brute force | Account hijacking (SSH, RDP, console) | Repeated login attempts | Account lockout |
| Web attack | Insecure web apps and APIs | SQL injection, XSS payloads | WAF rules |

## Datasets and features

| Dataset | Role | Details |
| --- | --- | --- |
| CSE-CIC-IDS2018 | Main training set | Captured on AWS, about 16.2M flows over 10 days; PCAPs 220 GB, CSVs several GB |
| CIC-IDS2017 | Validation and test | Five-day lab capture, same CICFlowMeter features; full set about 48 GB |
| UNSW-NB15 | Optional external test | 49 features, 2.5M records, different attack categories, weak match for brute force and web |

Features per flow: ports, duration, packet and byte counts, packet length and inter-arrival statistics, TCP flag counts, rates.

## Multi-label design

Each 10-second window answers three yes/no questions, each with its own output. Label order is \[DDoS, BruteForce, Web\].

| Label | Meaning | Label | Meaning |
| --- | --- | --- | --- |
| 000 | Benign | 110 | DDoS + brute force |
| 100 | DDoS | 101 | DDoS + web |
| 010 | Brute force | 011 | Brute force + web |
| 001 | Web | 111 | All three |

## System and testbed

The proposed detector sits at the gateway or virtual switch in front of tenant VMs. The isolated VirtualBox lab has a Kali Linux attacker, an Ubuntu victim (web server, DVWA, SSH) and a detector/gateway VM. It uses an internal network only, and the team's own VMs are the only targets.

Python pipeline:

1. **Attack:** launch hping3, Hydra and sqlmap; log start and stop times.
2. **Capture:** tcpdump or scapy, grouped into 10-second windows.
3. **Detect:** the trained model predicts labels, using the same feature code as training.
4. **Respond:** trigger iptables, fail2ban and ModSecurity.
5. **Evaluate:** parse logs into F1, latency and attack success.

Evidence kept: ground-truth attack times, detector log, victim logs, response log and packet captures.

## Evaluation plan

- **Runs:** protection off (baseline) and on; single, paired and triple attacks mixed with normal traffic; 5 to 10 repeats per scenario.
- **Outcomes:** attack success rate before and after, time to detection and to block, availability during DDoS, legitimate users wrongly blocked, per-attack F1 and exact-match accuracy.
- Prevention is claimed only after these results are measured.

## Implementation (added)

| File | Purpose |
| --- | --- |
| colab\_download\_and\_train.ipynb | Downloads both datasets into Google Drive, then runs training |
| multivector.py | Cleans flows, maps labels, builds windows, overlays all 8 combinations, trains and scores |
| DEMO\_synthetic\_train.csv, DEMO\_synthetic\_test.csv | Sample output made from fake flows, for checking the format only |

- **Model:** Random Forest with three outputs, as a baseline. The slides name no algorithm.
- **Overlay:** benign background plus one window from each active attack, with window statistics as features.
- **Leakage control:** source windows are split into train and test before overlaying.
- **Labels:** DoS, bot, infiltration and port scan flows are dropped.
- **Single-to-combined test:** train on benign and single attacks, test on combined ones, which addresses the research gap.

To run: put multivector.py in MyDrive/MultiVector, open the notebook in Google Colab and run the cells in order.

## Limitations

- Concurrent attacks are synthetic overlays, not real concurrent captures.
- Few web attack samples limit web-involving combinations.
- *(added)* The CIC-IDS2017 CSVs used here are expected to lack timestamps, so the code groups every 50 consecutive flows into a pseudo-window. Its scores are not directly comparable with true 10-second windows.
- *(added)* The lab needs CICFlowMeter-compatible feature extraction; scapy capture alone does not produce these features.

## Future work

- Predict the next attack with sequence models (LSTM, Transformer).
- Deploy on a real cloud platform and measure latency at scale.
- Add attack types such as botnet and infiltration.
- Validate on real concurrent attack captures.

## Conclusion

The project frames concurrent DDoS, brute force and web attacks as multi-label detection for cloud environments, with the detector proposed as a protection layer and prevention to be tested in an automated lab.
