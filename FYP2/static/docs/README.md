# Local documentation files

These files ship with the backend. The API documentation works without a package manager or internet access at runtime.

- The swagger folder contains the JavaScript bundle, stylesheet and favicon from the npm package `swagger-ui-dist@5.36.0`.
- The redoc folder contains the standalone bundle from `redoc@2.5.4`. Its optional remote logo component returns null, the same result as a failed image load. The text credit and link remain in place.
- Each folder contains the upstream licence and bundle notices.

When updating either bundle, check that the documentation loads from localhost with external requests blocked. In particular, check the optional logo, Google Fonts, favicon and Swagger validator.
