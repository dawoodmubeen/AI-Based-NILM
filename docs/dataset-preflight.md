# Local dataset preflight

The supplied PRECON workspace contains all 42 expected House CSVs, totaling 1,084,207,049 bytes. Their headers were inspected without uploading the data. Every file header contains Date_Time and Usage_kW. This is an existence/header check, not a complete content validation.

Observed schema issues justify explicit mapping review:

- House1 includes both AC_DR_kW and AC_Dr_kW; they must not be silently merged after lowercasing.
- Several houses include suffixed channels such as AC_kW.1 and AC_BR_kW.2; these require interpretation rather than automatic summation.
- House8 has Regrigerator_kW; the workflow deliberately treats an unreviewed spelling as ambiguous.
- Some households contain only Date_Time and Usage_kW and therefore cannot contribute supervised appliance labels.
- AC_UPS, room, kitchen, laundry and UPS channels can denote combined loads or circuits, not dedicated appliance ground truth.

Notebook 01 performs full content inventory on Drive. No household values, trained artifacts or experimental performance from this local check are included in the new source release.
