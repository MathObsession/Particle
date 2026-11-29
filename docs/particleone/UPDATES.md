# In-app updates

ParticleOne uses Sparkle 2.9.6. The application checks its signed appcast at launch. A newer compatible build shows an arrow-in-circle icon at the top right, without restoring the removed top bar. Settings → App updates and ParticleOne → Check for updates provide manual controls. The icon opens Sparkle’s download/install interface; installation requires the user to choose it. Updates verify Ed25519 signatures before extraction and replace the same application, then restart it. Conversations, settings, memories and models are outside the bundle and are not included in update archives.

Updates cannot start during loading or generation. If a response begins while the installer dialog is open, restart preparation waits for that response to finish, saves state and shuts down the single owned model worker before proceeding.

## One-time bootstrap on this Mac

The older app cannot gain an updater without being replaced once. Run `Scripts/particleone/install_bootstrap.py` after building the first updater-enabled release. This installs `~/Applications/Particle.app` without launching it or replacing a running app. Quit any older copy normally, then open this stable copy. Subsequent updates replace this location through Sparkle.

## Publish future local builds

Minor upgrades append or increment a fourth component, for example `0.6.1.1`.
Features and model additions increment the third component and drop the fourth,
for example `0.6.2`. Sparkle orders releases using the increasing build number
in the separately signed appcast.

```sh
cd /Users/lakshyaprajapati/Repositories/Particle
Scripts/release_particleone.sh
```

This compiles and packages into a reusable internal staging directory, assigns an increasing UTC timestamp build number, verifies the archive and code signature, signs both archive and appcast, and publishes the feed. No version-named app folder needs to be opened. Use `--version 0.3.1` to change the display version; build numbers still increase automatically. The user requires current-version-only retention. After successful publication, older distribution archives are deleted. After verified installation, older app builds and cached copies are deleted too. An older download in progress may need to restart against the current feed. Models and user data remain separate.

The development feed is `http://127.0.0.1:49271/appcast.xml`. A per-user LaunchAgent named `app.particleone.update-host` serves only the signed feed and app archives, bound exclusively to loopback. Directory listings, symlinks and other files are rejected. Host and release files live under `~/Library/Application Support/ParticleOneUpdates`, separate from workspace data. The local app polls once per minute; a build reaches an open updater-enabled copy on its next check. Settings also permits an immediate check. Failed offline checks retain the installed app.

The private signing key stays in macOS Keychain under account `particleone-publisher`; only its public key is in `update-channel.json` and the app. Losing this key requires a separately planned trust migration. Never put it into source or an app bundle. Publishing does not silently install or restart the user's app.

To stop the development server: `launchctl bootout gui/$(id -u)/app.particleone.update-host`. Its plist is `~/Library/LaunchAgents/app.particleone.update-host.plist`. Stopping it does not remove the app or model. This is a local development channel, not an Internet push service.

## Public distribution

Public tester archives and the checksum-verifying installer are published through GitHub Releases. The signed in-app channel on the development Mac uses the loopback feed. An HTTPS in-app channel requires a matching `--update-feed` and `--update-public-key` at packaging time, plus a hosted signed appcast and archive. Developer ID signing and notarization are separate distribution steps. HTTPS builds poll every six hours. [GitHub Releases](https://github.com/MathObsession/Particle/releases)

References: [Sparkle setup](https://sparkle-project.org/documentation/), [publishing](https://sparkle-project.org/documentation/publishing/), [customization](https://sparkle-project.org/documentation/customization/).

From 0.3.0 the product/bundle is Particle.app and archives use the Particle- prefix. Existing bundle identity, update key, localhost feed and compatibility cask token remain unchanged. The server accepts both old and new archive names.


## Mandatory release cleanup

Every new release keeps only its current version/build. The publisher removes older Particle/ParticleOne ZIPs from staging, the local feed and Homebrew downloads. The local installer verifies the new app before removing older app/cache copies. For a Sparkle-installed update, finish the release with:

```sh
python3 Scripts/particleone/cleanup_releases.py
```

The cleanup verifies the current installed bundle and matches only Particle app identities and archive names in known distribution/cache folders. A running older copy is reported for normal closure rather than deleted while active. Preserve source history, test evidence, models and private workspace data.
