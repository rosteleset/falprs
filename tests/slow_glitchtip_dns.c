/* Local resolver for the isolated GlitchTip shutdown test process. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <netdb.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

int getaddrinfo(const char *host, const char *service, const struct addrinfo *hints,
                struct addrinfo **result) {
    if (host && strcmp(host, "slow-glitchtip.test") == 0) {
        fputs("GlitchTip DNS lookup started\n", stderr);
        sleep(5);
        fputs("GlitchTip DNS lookup finished\n", stderr);
        return EAI_AGAIN;
    }
    int (*resolve)(const char *, const char *, const struct addrinfo *, struct addrinfo **) =
        dlsym(RTLD_NEXT, "getaddrinfo");
    return resolve(host, service, hints, result);
}
