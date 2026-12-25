# Mail

The gym can send you a mail as soon as a [hunt](BUG_HUNTING.md) proves a new bug, and a short summary when the hunt ends. You can answer these mails with one word to judge bugs.

Mails are sent from your own Gmail address to the same address, and to nobody else. They contain no file paths of your computer. A mail problem never stops a hunt.

## Set it up

You need a Gmail account with 2-Step Verification and a Google [app password](https://myaccount.google.com/apppasswords). Your normal password does not work.

```bash
goldsrc-gym mail setup YOUR_GMAIL_ADDRESS
```

The command asks for the app password and sends a test mail. It stores the password in the Windows Credential Manager and never in a file.

### On Linux

`mail setup` cannot finish on Linux yet, because it can only store the password on Windows. You can do the same by hand:

1. Set the environment variable `GSR_MAIL_PASSWORD` to the app password.
2. Create the file `~/.cache/goldsrc-gym/mail.json` with this content:

   ```json
   {"address": "YOUR_GMAIL_ADDRESS"}
   ```

3. Run `goldsrc-gym mail status`. It says whether mail is on.

## Judge bugs by replying

```bash
goldsrc-gym mail replies
```

While this command runs, it looks for new replies every 30 seconds. Write one of these words, and nothing else, in the first line of your reply:

| Word | What happens |
| :--- | :--- |
| `real` or `real bug` | The bug is marked as real |
| `false` or `false alarm` | The bug is marked as a false alarm |
| `undo` | The bug waits for your verdict again |
| `status` | You get a mail with the running hunt and all open bugs |

Every reply that was followed is confirmed by mail. Good to know:

- Only mails that were sent after the first start of `mail replies` can be answered. Each one contains a secret code that belongs to one bug.
- A summary only understands `status`, because it is not about one bug.
- Replies from the last two days count, also if the command was not running at that time.
- A verdict cannot be changed by mail once the bug is a GitHub issue.

## What the gym reads

A reply only counts if it comes from your own address, contains the secret code of the original mail, and has one of these words as its first line. Everything else is ignored, and no text from a mail is ever run.

The mailbox is opened read-only, so nothing is deleted or marked as read. The gym only looks at mails from your own address that have `gsr` in the subject. It uses the same app password for sending and reading.

## Switch it off

```bash
goldsrc-gym mail off
```

This deletes the settings, the secret for replies and the stored password. You can also delete the app password in your Google account.
