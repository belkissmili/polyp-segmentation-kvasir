# Journal des difficultés rencontrées

## D1 — Échec SSL au téléchargement de Kvasir-SEG
**1. Problème** : `scripts/download_data.py` ne peut pas télécharger le dataset.

**2. Message observé** (Python 3.12.10, Windows) :
```
Echec (<urlopen error [SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local issuer certificate (_ssl.c:1010)>)
```

**3. Causes possibles** : (a) le magasin de certificats de Python ne contient pas l'autorité du serveur Simula ; (b) chaîne de certificats incomplète côté serveur ; (c) proxy/antivirus qui intercepte le HTTPS.

**4. Solutions envisagées** : désactiver la vérification SSL (rejeté : peu sûr) ; télécharger avec `curl` (utilise le magasin Windows) ; téléchargement manuel.

**5. Résultat** : **Solution retenue** : repli automatique sur `curl` dans `download_data.py` (la vérification SSL reste active). Après correction : `E:\polyp-seg\dataaw\Kvasir-SEG: 1000 images, 1000 masques`, archive de 46 227 172 octets. Problème résolu.
