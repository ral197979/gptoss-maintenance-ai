# BUILD_REPORT.md — FacilityHub Pro v2.63.0

## Summary

Twenty-fifth iteration: PMSchedules PATCH validation (last unguarded PATCH route), IoT threshold editor label associations and view toggle accessibility, Settings API key form label associations.

---

## What Changed

### Security — PMSchedules PATCH Validation

| Validator | Rule | File |
|-----------|------|------|
| `name` | `.trim().isLength({min:1, max:200})` | pmschedules.js:78 |
| `status` | `.isIn(['active','inactive','paused'])` | pmschedules.js:79 |
| `frequency` | `.trim().isLength({max:50})` | pmschedules.js:80 |
| `estimated_hours` | `.isFloat({min:0})` | pmschedules.js:81 |
| `meter_threshold` | `.isFloat({min:0})` | pmschedules.js:82 |
| `compliance` | `.isBoolean()` | pmschedules.js:83 |
| `next_due` | `.isISO8601()` | pmschedules.js:84 |

### Accessibility — IoTPage

| Element | Change | File |
|---------|--------|------|
| Min threshold label/input | `htmlFor="threshold-min"` / `id="threshold-min"` | IoTPage.jsx |
| Max threshold label/input | `htmlFor="threshold-max"` / `id="threshold-max"` | IoTPage.jsx |
| Alert email label/input | `htmlFor="threshold-email"` / `id="threshold-email"` | IoTPage.jsx |
| Grid view button | `aria-label="Grid view"`, `aria-pressed` | IoTPage.jsx |
| List view button | `aria-label="List view"`, `aria-pressed` | IoTPage.jsx |

### Accessibility — SettingsPage

| Element | Change | File |
|---------|--------|------|
| API key name label/input | `htmlFor="apikey-name"` / `id="apikey-name"` | SettingsPage.jsx |
| API key expires label/input | `htmlFor="apikey-expires"` / `id="apikey-expires"` | SettingsPage.jsx |

---

## Verification

| Check | Status |
|-------|--------|
| Frontend build | Pass (zero errors) |
| Backend lint (`--max-warnings=0`) | Pass |
| Frontend lint (`--max-warnings=0`) | Pass |
| No hardcoded secrets | Pass |
| No `console.log/warn/error` in production paths | Pass |
| `.gitignore` covers all patterns | Pass |
