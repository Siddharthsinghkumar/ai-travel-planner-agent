# Pilot invite provisioning

Create a server-side mapping outside this git worktree:

```sh
python scripts/create_pilot_invites.py --count 5 --output /secure/path/pilot-auth.txt
```

The utility generates URL-safe, high-entropy tokens, validates the resulting
`principal_id:token` CSV with the application's existing parser, creates the
file with mode `0600`, and refuses to overwrite an existing file. It never
prints token values. Keep the file out of source control and inject its
The output is the raw, single-line CSV value (not a dotenv assignment). Use
the file's contents as the value of `AUTH_BEARER_TOKENS` through the server
operator's secret-management process before redeploying; do not commit or
paste the value into source files.

To revoke a traveler, remove that traveler's complete `principal_id:token`
entry from the secret configuration, then redeploy or restart the server so
the new `AUTH_BEARER_TOKENS` value is loaded. Do not edit the generated file in
place if it is the source of an active deployment; update the secret through
the deployment secret-management process and verify the old token is rejected.
