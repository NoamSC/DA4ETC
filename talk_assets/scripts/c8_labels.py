#!/usr/bin/env python
"""Talk C8: first-pass table of every label (180 CESNET-TLS-Year22 + 50 CESNET-QUICEXT-25) with the server-name patterns that
define it, a draft category and a guess whether a lab could script its traffic. DRAFT for the author to correct.

Definitions (the datasets' own labeling rules, CESNET servicemap.csv: Service, Service Provider, Tag, Service Category, Domains):
  TLS   https://liberouter.org/datazoo/download?bucket=cesnet-tls-year22&file=servicemap.csv (the file cesnet-datazoo downloads
        with the dataset; saved to talk_assets/data/c8_download/tls_year22/servicemap.csv); 180 tags = label_mapping.json.
  QUIC  /home/anatbr/dataset/CESNET-QUICEXT-25/datazoo/servicemap.csv (the map the paper's QUIC labels were rebuilt with,
        b1_label_weeks.py); the 50 paper classes (google-background, facebook-background excluded).
category (draft): user-facing app/site | background service of an app | OS/telemetry/update | third-party (ads/CDN/tracking)
  = default by CESNET's Service Category (CAT_DEFAULT), then per-tag overrides (CAT_TAG) where the category misleads.
lab_scriptable (guess): yes | partly | no; uncertain = 'Y' where the guess depends on facts not checked (accounts, devices,
  traffic timing). lab_note says why. Rules: public sites/apps -> yes; needs an institutional/bank/national-ID account or a
  specific device -> partly; vendor-timed traffic (updates, telemetry, push) -> partly; third-party ads -> partly (content set
  by auctions); embedded CDNs -> yes (load any page that embeds them).
Output: talk_assets/labels.csv
Run (repo root): python -I talk_assets/scripts/c8_labels.py
"""
import csv
import json

import pandas as pd

ROOT = '/home/anatbr/students/noamshakedc/da4etc'
U, B, O, T = ('user-facing app/site', 'background service of an app', 'OS/telemetry/update', 'third-party (ads/CDN/tracking)')
CAT_DEFAULT = {
    'Advertising': T, 'Analytics & Telemetry': O, 'Antivirus': B, 'Authentication': B, 'Authentication services': B,
    'File sharing': U, 'Games': U, 'Information systems': U, 'Instant messaging': U, 'Internet banking': U, 'Location': O,
    'Mail': U, 'Media': U, 'Music': U, 'Notifications': B, 'Other APIs': B, 'Other services': U,
    'Other services and APIs': U, 'Remote desktop': U, 'Search': U, 'Social': U, 'Software updates': O,
    'Streaming media': T, 'Videoconferencing': U, 'Virtual assistant': U, 'Weather': U, 'default': U}
CAT_TAG = {   # overrides (both datasets unless the tag exists in one only)
    'adobe-analytics': T, 'loggly': T, 'alza-logapi': B, 'firebase-crashlytics': T, 'usercentrics': T,
    'microsoft-defender': O, 'malwarebytes-telemetry': O, 'eset-ts': O, 'apple-ocsp': O,
    'google-recaptcha': T, 'facebook-connect': T, '3dsecure': B, 'mozilla-location': B, 'maps-cz': U,
    'facebook-media': B, 'seznam-media': B, 'super-media': B, 'alza-cdn': B, 'google-fonts': T, 'font-awesome': T,
    'microsoft-push': O, 'apple-pancake': O, 'doh': O, 'dns-doh': O, 'obalky-knih': T, 'google-services': O,
    'signageos': B, 'adobe-search': B, 'docker-registry': B, 'npm-registry': B, 'unpkg': T, 'microsoft-weather': B,
    'opera-weather': B, 'google-safebrowsing': B, 'google-autofill': B, 'facebook-graph': B, 'microsoft-substrate': B,
    'apple-privaterelay': O, 'google-usercontent': B, 'facebook-rupload': B, 'joinhoney': B, 'google-gstatic': T,
    'jsdelivr': T, 'cloudflare-cdnjs': T, 'youtube': U, 'spotify': U, 'google-conncheck': O,
    'sumava-camdata': U, 'google-translate': U, 'google-pay': U, 'google-calendar': U, 'chrome-remotedesktop': U,
    'microsoft-outlook': U, 'uber': U, 'google-www': U, 'google-play': U,
}
UNC_CAT = {'google-services', 'google-play', 'apple-pancake', 'sumava-camdata', 'signageos', 'google-usercontent',
           'joinhoney', 'facebook-connect', 'obalky-knih', 'microsoft-weather', 'unitygames', 'unity-games', 'grammarly',
           'alza-bnr', 'alza-cdn', 'firebase-crashlytics', 'google-userlocation', 'mcafee-ccs', 'sukl-erecept', 'r2d2',
           'mlp-search', 'nvidiagfe-services', 'eset-edf'}

INST = {'cesnet-login', 'ctu-idp2', 'vsb-sso', 'cesnet-filesender', 'owncloud', 'cesnet-nerd', 'cesnet-gerrit', 'cesnet-perun',
        'ctu-kos', 'ctu-kosapi', 'moodle', 'redmine', 'vse-insis', 'ctu-matrix', 'cesnet-kalendar', 'ctu-felmail',
        'gitlab'}   # gitlab = CTU / CESNET instances (servicemap Domains)
NATID = {'uzis-ocko', 'uzis-api', 'datova-schranka', 'sukl-authentication', 'sukl-erecept', 'sukl-api', 'vzp-api'}
BANK = {'fio-ib', 'rb-ib', 'airbank-ib', 'kb-ib', '3dsecure', 'revolut', 'google-pay'}
DEVICE = {'xiaomi-tracking': 'Xiaomi phone', 'xiaomi-accounts': 'Xiaomi phone', 'hicloud-conncheck': 'Huawei phone',
          'hicloud-logservice': 'Huawei phone', 'nvidiagfe-events': 'NVIDIA GPU + GeForce Experience',
          'nvidiagfe-services': 'NVIDIA GPU + GeForce Experience', 'amazon-alexa': 'Echo device + voice', 'apple-siri':
          'Apple device + voice', 'xbox-live': 'Xbox / Windows gaming', 'signageos': 'digital-signage players',
          'vmware-vcsa': 'own vCenter install', 'autodesk': 'licensed Autodesk software', 'o2tv': 'O2 TV subscription',
          'netflix': 'paid subscription', 'amazon-prime': 'paid subscription', 'riot-games': 'game client + account',
          'apple-pancake': 'Apple device', 'apple-privaterelay': 'iCloud+ subscription',
          'eset-edtd': 'ESET business license (cloud sandbox)', 'eset-esa': 'ESET business 2FA server',
          'bitdefender-gravityzone': 'Bitdefender business license', 'salesforce': 'Salesforce org account'}
VENDOR_TIMED = {O, }
SCRIPT_YES_O = {'google-conncheck', 'doh', 'dns-doh', 'apple-ocsp', 'firefox-settings', 'microsoft-settings'}


def lab(tag, cat):
    if tag in NATID:
        return 'no', 'Y', 'needs Czech eID / health-system credentials'
    if tag in BANK:
        return 'partly', 'Y', 'needs real bank or card accounts (test accounts rarely exist)'
    if tag in INST:
        return 'partly', 'Y', 'institutional account (CESNET / Czech university); a member lab could script it'
    if tag in DEVICE:
        return 'partly', 'Y', f'needs {DEVICE[tag]}'
    if cat == O:
        if tag in SCRIPT_YES_O:
            return 'yes', '', 'fires when the OS/browser starts or connects; easy to trigger'
        return 'partly', 'Y', 'runs on the vendor schedule (updates/telemetry); a lab can host the OS but not choose when'
    if cat == T:
        if any(k in tag for k in ('fonts', 'font-awesome', 'cdnjs', 'jsdelivr', 'unpkg', 'gstatic')):
            return 'yes', '', 'loaded by any page that embeds it'
        return 'partly', 'Y', 'reached via sites that embed it; ads/tracking content depends on auctions and user profile'
    if cat == B:
        if tag.endswith(('push', 'notifications', 'epns')):
            return 'partly', 'Y', 'push traffic is server-timed; a lab can keep the app running'
        return 'yes', '', 'triggered by running the parent app/browser'
    return 'yes', '', 'public app/site; browser or app automation (test account where needed)'


def rows(ds, path, keep):
    sm = pd.read_csv(path).fillna('').set_index('Tag')
    out = []
    for tag in keep:
        r = sm.loc[tag]
        cat = CAT_TAG.get(tag, CAT_DEFAULT[r['Service Category']])
        ls, unc, note = lab(tag, cat)
        out.append(dict(dataset=ds, label=tag, service=r['Service'], provider=r['Service Provider'],
                        cesnet_category=r['Service Category'], server_name_patterns=r['Domains'], category=cat,
                        category_uncertain='Y' if tag in UNC_CAT else '', lab_scriptable=ls, lab_uncertain=unc,
                        lab_note=note))
    return out


tls = sorted(json.load(open('/home/anatbr/dataset/CESNET-TLS-Year22_v2/label_mapping.json')))
quic = json.load(open(f'{ROOT}/results/anatomy/quic/source_final/classes.json'))['classes']
R = rows('CESNET-TLS-Year22', f'{ROOT}/talk_assets/data/c8_download/tls_year22/servicemap.csv', tls) + \
    rows('CESNET-QUICEXT-25', '/home/anatbr/dataset/CESNET-QUICEXT-25/datazoo/servicemap.csv', sorted(quic))
assert len(R) == 230, len(R)
with open(f'{ROOT}/talk_assets/labels.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(R[0]))
    w.writeheader()
    w.writerows(R)
df = pd.DataFrame(R)
print(df.groupby(['dataset', 'category']).size().to_string())
print(df.groupby(['dataset', 'lab_scriptable']).size().to_string())
print('uncertain category', (df.category_uncertain == 'Y').sum(), 'uncertain lab', (df.lab_uncertain == 'Y').sum())
