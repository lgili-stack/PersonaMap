// Persona Map.app — a native Mac window around web/index.html.
// Objective-C + WebKit, compiled with clang by build.sh (no Xcode project needed).
//
// Security model (README, "As a Mac app"):
//   - App Sandbox, set by build.sh's entitlements: read-only access to this project's web/ folder
//     and to files you pick in the Open panel. No writes outside the app's container. Outgoing
//     connections are permitted only because WebKit's own processes need them; the page's CSP blocks its own.
//   - Hardened runtime: no injected libraries, no debugger attach.
//   - The page is served from a private read-only app:// scheme confined to web/ (no "..", no
//     hidden files, no symlinks out), with a Content-Security-Policy that blocks inline and remote code.
//   - The page can ask the window for exactly three things: set the title-bar theme, log a line, and
//     open one Neuronpedia feature page, given only a whole number in range (the address is fixed
//     here, at most one page a second). It cannot run programs, open files or other links, or
//     navigate anywhere else.
//
// Features:
//   - <input type=file> opens a native Open panel (WKWebView shows none without it): the page's
//     "Load measured paths…" button and File › Open Paths File… (⌘O).
//   - File › Simulated / Measured / Watch Measured (⌘1 ⌘2 ⌘3) reload the page with ?paths= or ?live=
//     pointing at web/data/measured_paths.json. If that file exists, the app opens on it.
//   - If the project folder moves, the app uses the copy of web/ bundled at build time.
//
// Debug: PersonaMap --snapshot out.png|- [--size 1400x900] [--query "paths=data/x.json"] [--eval "js"]
//   renders once and quits; "-" writes the PNG to stdout (works inside the sandbox).
//   Web Inspector, off by default: defaults write local.personamap.app ShellInspectable -bool YES
#import <Cocoa/Cocoa.h>
#import <WebKit/WebKit.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

static NSString *const kScheme = @"app";
static NSString *const kHost = @"local";
static NSString *const kMeasured = @"data/measured_paths.json";  // where tools/gpu_measure.py writes
static NSString *const kCSP = @"default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                               "img-src 'self'; base-uri 'none'; form-action 'none'";
static const unsigned long long kMaxFile = 64ull << 20;  // 64 MB
// Neuronpedia's page for one Gemma Scope feature (layer 22, 131,072 features); %ld is the index.
static NSString *const kFeatureURL = @"https://www.neuronpedia.org/gemma-2-27b/22-gemmascope-res-131k/%ld";
static const long kFeatureCount = 131072;

static NSColor *ColorFromHex(NSString *hex, NSColor *fallback) {
    unsigned v = 0;
    if ([hex isKindOfClass:[NSString class]] && hex.length == 7 && [hex hasPrefix:@"#"] &&
        [[NSScanner scannerWithString:[hex substringFromIndex:1]] scanHexInt:&v])
        return [NSColor colorWithSRGBRed:((v >> 16) & 255) / 255.0 green:((v >> 8) & 255) / 255.0 blue:(v & 255) / 255.0 alpha:1];
    return fallback;
}

static void Log(NSString *s) { fprintf(stderr, "%s\n", s.UTF8String ?: ""); }

#pragma mark - read-only scheme confined to the root

@interface RootScheme : NSObject <WKURLSchemeHandler>
@property (copy) NSURL *root;
@end

@implementation RootScheme
+ (NSString *)typeFor:(NSString *)ext {
    NSDictionary *t = @{@"html": @"text/html; charset=utf-8", @"js": @"text/javascript; charset=utf-8",
                        @"css": @"text/css; charset=utf-8", @"json": @"application/json; charset=utf-8",
                        @"svg": @"image/svg+xml", @"png": @"image/png", @"jpg": @"image/jpeg"};
    return t[ext.lowercaseString] ?: @"application/octet-stream";
}
- (NSData *)fileFor:(NSURL *)url method:(NSString *)method {
    if (![method isEqualToString:@"GET"] || ![url.host isEqualToString:kHost]) return nil;
    NSString *rel = url.path.stringByRemovingPercentEncoding ?: @"";
    while ([rel hasPrefix:@"/"]) rel = [rel substringFromIndex:1];
    if (rel.length == 0) rel = @"index.html";
    for (NSString *part in rel.pathComponents)
        if ([part hasPrefix:@"."]) return nil;  // no "..", no hidden files
    NSURL *root = self.root.URLByStandardizingPath.URLByResolvingSymlinksInPath;
    NSURL *file = [root URLByAppendingPathComponent:rel].URLByStandardizingPath.URLByResolvingSymlinksInPath;
    if (![file.path hasPrefix:[root.path stringByAppendingString:@"/"]]) return nil;  // symlinks can't lead out
    NSDictionary *a = [[NSFileManager defaultManager] attributesOfItemAtPath:file.path error:nil];
    if (![a.fileType isEqualToString:NSFileTypeRegular] || a.fileSize > kMaxFile) return nil;
    return [NSData dataWithContentsOfURL:file];
}
- (void)webView:(WKWebView *)webView startURLSchemeTask:(id<WKURLSchemeTask>)task {
    NSURL *url = task.request.URL;
    NSData *data = [self fileFor:url method:task.request.HTTPMethod ?: @"GET"];
    NSInteger status = data ? 200 : 404;
    if (!data) data = [@"not found" dataUsingEncoding:NSUTF8StringEncoding];
    NSString *type = status == 200 ? [RootScheme typeFor:url.path.pathExtension.length ? url.path.pathExtension : @"html"] : @"text/plain";
    NSDictionary *h = @{@"Content-Type": type, @"Content-Length": [@(data.length) stringValue], @"Cache-Control": @"no-store",
                        @"X-Content-Type-Options": @"nosniff", @"Content-Security-Policy": kCSP};
    [task didReceiveResponse:[[NSHTTPURLResponse alloc] initWithURL:url statusCode:status HTTPVersion:@"HTTP/1.1" headerFields:h]];
    [task didReceiveData:data];
    [task didFinish];
}
- (void)webView:(WKWebView *)webView stopURLSchemeTask:(id<WKURLSchemeTask>)task {}
@end

#pragma mark - app

@interface AppDelegate : NSObject <NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandler, NSMenuItemValidation>
@property (strong) NSWindow *window;
@property (strong) WKWebView *web;
@property (strong) RootScheme *scheme;
@property (copy) NSURL *root;
@property (copy) NSString *page, *appName, *snapshotPath, *snapshotEval;
@property (copy) NSString *query;  // the page's query string: "", "paths=…" or "live=…"
@property NSSize snapshotSize;
@property (strong) NSDate *lastFeatureOpen;
@end

@implementation AppDelegate

- (instancetype)init {
    if ((self = [super init])) {
        NSBundle *b = NSBundle.mainBundle;
        NSString *root = [b objectForInfoDictionaryKey:@"ShellRoot"];
        _root = [NSURL fileURLWithPath:root ?: @"/nonexistent" isDirectory:YES].URLByStandardizingPath;
        _page = @"index.html";
        _appName = [b objectForInfoDictionaryKey:@"CFBundleName"] ?: @"Persona Map";
        if (![[NSFileManager defaultManager] isReadableFileAtPath:[_root URLByAppendingPathComponent:_page].path]) {
            // project folder moved, renamed, or Desktop access was declined: use the bundled copy
            Log([NSString stringWithFormat:@"can't read %@; using the bundled copy", _root.path]);
            _root = [b.resourceURL URLByAppendingPathComponent:@"web" isDirectory:YES];
        }
        NSArray<NSString *> *args = NSProcessInfo.processInfo.arguments;
        for (NSUInteger i = 1; i + 1 < args.count; i++) {
            if ([args[i] isEqualToString:@"--snapshot"]) _snapshotPath = args[i + 1];
            if ([args[i] isEqualToString:@"--eval"]) _snapshotEval = args[i + 1];
            if ([args[i] isEqualToString:@"--query"]) _query = args[i + 1];
            if ([args[i] isEqualToString:@"--size"]) {
                NSArray *wh = [args[i + 1] componentsSeparatedByString:@"x"];
                if (wh.count == 2) _snapshotSize = NSMakeSize([wh[0] doubleValue], [wh[1] doubleValue]);
            }
        }
        if (!_snapshotPath) _snapshotEval = nil;  // --eval is for headless checks only
        // open on the real measurements once a GPU run has produced them
        if (!_query) _query = [self hasMeasured] ? [@"paths=" stringByAppendingString:kMeasured] : @"";
    }
    return self;
}

- (BOOL)hasMeasured {
    return [[NSFileManager defaultManager] isReadableFileAtPath:[self.root URLByAppendingPathComponent:kMeasured].path];
}

- (void)loadPage {
    NSString *q = self.query.length
        ? [@"?" stringByAppendingString:[self.query stringByAddingPercentEncodingWithAllowedCharacters:NSCharacterSet.URLQueryAllowedCharacterSet]] : @"";
    [self.web loadRequest:[NSURLRequest requestWithURL:[NSURL URLWithString:
        [NSString stringWithFormat:@"%@://%@/%@%@", kScheme, kHost, self.page, q]]]];
}

- (void)applicationDidFinishLaunching:(NSNotification *)note {
    NSApp.mainMenu = [self buildMenu];
    WKWebViewConfiguration *cfg = [WKWebViewConfiguration new];
    cfg.websiteDataStore = [WKWebsiteDataStore nonPersistentDataStore];  // nothing written to disk by the page
    self.scheme = [RootScheme new];
    self.scheme.root = self.root;
    [cfg setURLSchemeHandler:self.scheme forURLScheme:kScheme];
    WKUserContentController *ucc = cfg.userContentController;
    [ucc addScriptMessageHandler:self name:@"shell"];
    NSString *theme = [[NSUserDefaults standardUserDefaults] stringForKey:@"ShellTheme"] ?: @"system";
    if (![@[@"light", @"dark"] containsObject:theme]) theme = @"system";
    NSString *boot = [NSString stringWithFormat:
        @"document.documentElement.classList.add('shell-mac');window.__SHELL_STORE=Object.freeze({theme:'%@'});"
         "window.addEventListener('error',function(e){try{webkit.messageHandlers.shell.postMessage({cmd:'log',msg:String(e.message)+' @'+e.lineno})}catch(_){}});",
        theme];
    [ucc addUserScript:[[WKUserScript alloc] initWithSource:boot injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:YES]];

    NSSize size = self.snapshotPath && self.snapshotSize.width > 0 ? self.snapshotSize : NSMakeSize(1280, 840);
    self.window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, size.width, size.height)
                                              styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                        NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                                backing:NSBackingStoreBuffered defer:NO];
    self.window.title = self.appName;
    self.window.titlebarAppearsTransparent = YES;
    NSColor *light = ColorFromHex([NSBundle.mainBundle objectForInfoDictionaryKey:@"ShellBG"], NSColor.windowBackgroundColor);
    NSColor *dark = ColorFromHex([NSBundle.mainBundle objectForInfoDictionaryKey:@"ShellBGDark"], NSColor.windowBackgroundColor);
    self.window.backgroundColor = [NSColor colorWithName:nil dynamicProvider:^NSColor *(NSAppearance *a) {
        return [[a bestMatchFromAppearancesWithNames:@[NSAppearanceNameAqua, NSAppearanceNameDarkAqua]] isEqualToString:NSAppearanceNameDarkAqua] ? dark : light;
    }];
    [self applyTheme:theme];
    self.window.minSize = NSMakeSize(560, 420);
    self.window.releasedWhenClosed = NO;
    self.window.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary;

    self.web = [[WKWebView alloc] initWithFrame:self.window.contentView.bounds configuration:cfg];
    self.web.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [self.web setValue:@NO forKey:@"drawsBackground"];  // no white flash before the page paints
    self.web.navigationDelegate = self;
    self.web.UIDelegate = self;
    if (@available(macOS 13.3, *)) self.web.inspectable = [[NSUserDefaults standardUserDefaults] boolForKey:@"ShellInspectable"];
    double zoom = [[NSUserDefaults standardUserDefaults] doubleForKey:@"ShellZoom"];
    if (zoom >= 0.7 && zoom <= 1.8) self.web.pageZoom = zoom;
    [self.window.contentView addSubview:self.web];

    if (self.snapshotPath) [self.window center];
    else {
        if (![self.window setFrameUsingName:@"ShellMain"]) [self.window center];
        [self.window setFrameAutosaveName:@"ShellMain"];
    }
    [self loadPage];
    if (self.snapshotPath) {
        // headless check: stay visible (an occluded web view stops rendering) but never take focus or clicks
        self.window.ignoresMouseEvents = YES;
        [self.window orderFrontRegardless];
        return;
    }
    [self.window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
}

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)app { return YES; }
- (BOOL)applicationSupportsSecureRestorableState:(NSApplication *)app { return YES; }

#pragma mark navigation: the page stays on app://local, and nothing else opens

- (BOOL)isOurs:(NSURL *)u { return [u.scheme isEqualToString:kScheme] && [u.host isEqualToString:kHost]; }

- (void)webView:(WKWebView *)webView decidePolicyForNavigationAction:(WKNavigationAction *)action
    decisionHandler:(void (^)(WKNavigationActionPolicy))decisionHandler {
    if ([self isOurs:action.request.URL]) { decisionHandler(WKNavigationActionPolicyAllow); return; }
    Log([NSString stringWithFormat:@"blocked navigation to %@", action.request.URL.absoluteString]);
    decisionHandler(WKNavigationActionPolicyCancel);
}

- (WKWebView *)webView:(WKWebView *)webView createWebViewWithConfiguration:(WKWebViewConfiguration *)configuration
    forNavigationAction:(WKNavigationAction *)action windowFeatures:(WKWindowFeatures *)features {
    Log([NSString stringWithFormat:@"blocked new window for %@", action.request.URL.absoluteString]);
    return nil;
}

// alert()/confirm() need native panels in WKWebView, or confirm() silently returns NO
- (void)webView:(WKWebView *)webView runJavaScriptAlertPanelWithMessage:(NSString *)message initiatedByFrame:(WKFrameInfo *)frame
    completionHandler:(void (^)(void))completionHandler {
    if (!self.snapshotPath) { NSAlert *a = [NSAlert new]; a.messageText = self.appName; a.informativeText = message; [a runModal]; }
    completionHandler();
}
- (void)webView:(WKWebView *)webView runJavaScriptConfirmPanelWithMessage:(NSString *)message initiatedByFrame:(WKFrameInfo *)frame
    completionHandler:(void (^)(BOOL))completionHandler {
    if (self.snapshotPath) { completionHandler(NO); return; }
    NSAlert *a = [NSAlert new]; a.messageText = message; [a addButtonWithTitle:@"OK"]; [a addButtonWithTitle:@"Cancel"];
    completionHandler([a runModal] == NSAlertFirstButtonReturn);
}

// <input type=file>: without this WKWebView shows no panel and the button does nothing
- (void)webView:(WKWebView *)webView runOpenPanelWithParameters:(WKOpenPanelParameters *)parameters
    initiatedByFrame:(WKFrameInfo *)frame completionHandler:(void (^)(NSArray<NSURL *> *))completionHandler {
    if (self.snapshotPath) { completionHandler(nil); return; }
    NSOpenPanel *p = [NSOpenPanel openPanel];
    p.message = @"Choose a paths file (for example measured_paths.json from a GPU run)";
    p.allowedContentTypes = @[UTTypeJSON];
    p.allowsMultipleSelection = NO;
    p.canChooseDirectories = NO;
    NSURL *data = [self.root URLByAppendingPathComponent:@"data" isDirectory:YES];
    if ([[NSFileManager defaultManager] fileExistsAtPath:data.path]) p.directoryURL = data;
    [p beginSheetModalForWindow:self.window completionHandler:^(NSModalResponse r) {
        completionHandler(r == NSModalResponseOK ? p.URLs : nil);
    }];
}

- (void)webView:(WKWebView *)webView didFinishNavigation:(WKNavigation *)navigation {
    if (!self.snapshotPath) return;
    if (self.snapshotEval.length) [self.web evaluateJavaScript:self.snapshotEval completionHandler:nil];
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1.6 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        [self.web takeSnapshotWithConfiguration:[WKSnapshotConfiguration new] completionHandler:^(NSImage *image, NSError *error) {
            NSData *png = image ? [[[NSBitmapImageRep alloc] initWithData:image.TIFFRepresentation] representationUsingType:NSBitmapImageFileTypePNG properties:@{}] : nil;
            if (!png) Log([NSString stringWithFormat:@"snapshot failed: %@", error.localizedDescription ?: @"no image"]);
            else if ([self.snapshotPath isEqualToString:@"-"]) { [[NSFileHandle fileHandleWithStandardOutput] writeData:png]; Log(@"snapshot written to stdout"); }
            else if ([png writeToFile:self.snapshotPath atomically:YES]) Log([@"snapshot written: " stringByAppendingString:self.snapshotPath]);
            else Log(@"snapshot not written (inside the sandbox, use --snapshot - and redirect stdout)");
            [NSApp terminate:nil];
        }];
    });
}

#pragma mark bridge: theme, log and one feature page, nothing else

- (void)userContentController:(WKUserContentController *)ucc didReceiveScriptMessage:(WKScriptMessage *)message {
    if (![message.body isKindOfClass:[NSDictionary class]] || ![self isOurs:message.frameInfo.request.URL]) return;
    NSDictionary *b = message.body;
    id cmd = b[@"cmd"], value = b[@"value"], msg = b[@"msg"];
    if ([cmd isEqual:@"theme"] && [value isKindOfClass:[NSString class]] && [@[@"light", @"dark", @"system"] containsObject:value]) {
        [self applyTheme:value];
        if (!self.snapshotPath) [[NSUserDefaults standardUserDefaults] setObject:value forKey:@"ShellTheme"];
    } else if ([cmd isEqual:@"feature"] && [value isKindOfClass:[NSNumber class]] &&
               CFGetTypeID((__bridge CFTypeRef)value) != CFBooleanGetTypeID()) {
        double d = [value doubleValue];
        if (!(d >= 0 && d < kFeatureCount && d == floor(d))) { Log(@"ignored feature: not an index"); return; }
        if (self.lastFeatureOpen && -[self.lastFeatureOpen timeIntervalSinceNow] < 1.0) { Log(@"ignored feature: too soon"); return; }
        self.lastFeatureOpen = [NSDate date];
        NSURL *u = [NSURL URLWithString:[NSString stringWithFormat:kFeatureURL, (long)d]];
        if (self.snapshotPath) Log([@"would open " stringByAppendingString:u.absoluteString]);
        else [[NSWorkspace sharedWorkspace] openURL:u];
    } else if ([cmd isEqual:@"log"]) {
        NSString *s = [msg description] ?: @"";
        Log([@"[web] " stringByAppendingString:s.length > 500 ? [s substringToIndex:500] : s]);
    } else {
        Log([NSString stringWithFormat:@"ignored bridge command: %@", [cmd isKindOfClass:[NSString class]] ? cmd : @"(not a string)"]);
    }
}

- (void)applyTheme:(NSString *)pref {
    if ([pref isEqualToString:@"light"]) self.window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameAqua];
    else if ([pref isEqualToString:@"dark"]) self.window.appearance = [NSAppearance appearanceNamed:NSAppearanceNameDarkAqua];
    else self.window.appearance = nil;  // follow macOS
}

#pragma mark menu

- (void)reloadPage:(id)sender { [self.web reload]; }
- (void)showData:(id)sender {
    NSURL *data = [self.root URLByAppendingPathComponent:@"data" isDirectory:YES];
    NSURL *measured = [self.root URLByAppendingPathComponent:kMeasured];
    [[NSWorkspace sharedWorkspace] activateFileViewerSelectingURLs:@[[self hasMeasured] ? measured : data]];
}
// page controls driven from the menu (evaluateJavaScript counts as a user gesture, so the file input opens)
- (void)openPathsFile:(id)sender { [self.web evaluateJavaScript:@"document.getElementById('file').click()" completionHandler:nil]; }
- (void)toggleTheme:(id)sender { [self.web evaluateJavaScript:@"document.getElementById('theme').click()" completionHandler:nil]; }
- (void)showCatalog:(id)sender { [self.web evaluateJavaScript:@"document.getElementById('catbtn').click()" completionHandler:nil]; }
- (void)showPaths:(NSMenuItem *)sender {
    NSArray *q = @[@"", [@"paths=" stringByAppendingString:kMeasured], [@"live=" stringByAppendingString:kMeasured]];
    self.query = q[MIN((NSUInteger)sender.tag, q.count - 1)];
    [self loadPage];
}
- (void)openHelp:(NSMenuItem *)sender {  // fixed addresses only; the page can't reach this
    NSArray *links = @[@"https://github.com/RavioliCoding/PersonaMap", @"https://arxiv.org/abs/2601.10387",
                       @"https://huggingface.co/datasets/lu-christina/assistant-axis-vectors",
                       @"https://www.neuronpedia.org/gemma-2-27b/22-gemmascope-res-131k"];
    if ((NSUInteger)sender.tag < links.count) [[NSWorkspace sharedWorkspace] openURL:[NSURL URLWithString:links[sender.tag]]];
}
- (void)setZoom:(double)z {
    z = MAX(0.8, MIN(1.6, round(z * 10) / 10));
    self.web.pageZoom = z;
    [[NSUserDefaults standardUserDefaults] setDouble:z forKey:@"ShellZoom"];
}
- (void)zoomIn:(id)sender { [self setZoom:self.web.pageZoom + 0.1]; }
- (void)zoomOut:(id)sender { [self setZoom:self.web.pageZoom - 0.1]; }
- (void)zoomReset:(id)sender { [self setZoom:1.0]; }

- (BOOL)validateMenuItem:(NSMenuItem *)item {
    if (item.action == @selector(showPaths:)) {
        NSString *q = self.query ?: @"";
        NSInteger current = [q hasPrefix:@"live="] ? 2 : [q hasPrefix:@"paths="] ? 1 : 0;
        item.state = item.tag == current ? NSControlStateValueOn : NSControlStateValueOff;
        return item.tag == 0 || [self hasMeasured];
    }
    return YES;
}

- (NSMenu *)buildMenu {
    NSMenu *bar = [NSMenu new];
    NSMenuItem *(^add)(NSMenu *, NSString *, SEL, NSString *, id) = ^NSMenuItem *(NSMenu *m, NSString *t, SEL a, NSString *k, id target) {
        NSMenuItem *it = [m addItemWithTitle:t action:a keyEquivalent:k]; it.target = target; return it;
    };
    NSMenu *(^top)(NSString *) = ^NSMenu *(NSString *title) {
        NSMenuItem *item = [NSMenuItem new]; NSMenu *m = [[NSMenu alloc] initWithTitle:title];
        item.submenu = m; [bar addItem:item]; return m;
    };
    NSString *n = self.appName;
    NSMenu *app = top(n);
    add(app, [@"About " stringByAppendingString:n], @selector(orderFrontStandardAboutPanel:), @"", nil);
    [app addItem:NSMenuItem.separatorItem];
    add(app, [@"Hide " stringByAppendingString:n], @selector(hide:), @"h", nil);
    add(app, @"Hide Others", @selector(hideOtherApplications:), @"h", nil).keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagOption;
    add(app, @"Show All", @selector(unhideAllApplications:), @"", nil);
    [app addItem:NSMenuItem.separatorItem];
    add(app, [@"Quit " stringByAppendingString:n], @selector(terminate:), @"q", nil);

    NSMenu *file = top(@"File");
    add(file, @"Open Paths File…", @selector(openPathsFile:), @"o", self);
    [file addItem:NSMenuItem.separatorItem];
    add(file, @"Simulated Paths", @selector(showPaths:), @"1", self).tag = 0;
    add(file, @"Measured Paths", @selector(showPaths:), @"2", self).tag = 1;
    add(file, @"Watch Measured Paths (Live)", @selector(showPaths:), @"3", self).tag = 2;
    [file addItem:NSMenuItem.separatorItem];
    add(file, @"Show Data Folder in Finder", @selector(showData:), @"O", self);
    add(file, @"Close Window", @selector(performClose:), @"w", nil);

    NSMenu *edit = top(@"Edit");  // without these, ⌘C/⌘V/⌘A do nothing in text fields
    add(edit, @"Undo", @selector(undo:), @"z", nil);
    add(edit, @"Redo", @selector(redo:), @"Z", nil);
    [edit addItem:NSMenuItem.separatorItem];
    add(edit, @"Cut", @selector(cut:), @"x", nil);
    add(edit, @"Copy", @selector(copy:), @"c", nil);
    add(edit, @"Paste", @selector(paste:), @"v", nil);
    add(edit, @"Select All", @selector(selectAll:), @"a", nil);

    NSMenu *view = top(@"View");
    add(view, @"Reload", @selector(reloadPage:), @"r", self);
    add(view, @"Switch Light / Dark", @selector(toggleTheme:), @"D", self);
    add(view, @"Persona Catalogue", @selector(showCatalog:), @"P", self);
    [view addItem:NSMenuItem.separatorItem];
    add(view, @"Bigger Text", @selector(zoomIn:), @"=", self);
    add(view, @"Smaller Text", @selector(zoomOut:), @"-", self);
    add(view, @"Actual Size", @selector(zoomReset:), @"0", self);
    [view addItem:NSMenuItem.separatorItem];
    add(view, @"Enter Full Screen", @selector(toggleFullScreen:), @"f", nil).keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagControl;

    NSMenu *win = top(@"Window");
    add(win, @"Minimize", @selector(performMiniaturize:), @"m", nil);
    add(win, @"Zoom", @selector(performZoom:), @"", nil);
    NSApp.windowsMenu = win;

    NSMenu *help = top(@"Help");
    add(help, @"Persona Map on GitHub", @selector(openHelp:), @"", self).tag = 0;
    add(help, @"The Assistant Axis Paper", @selector(openHelp:), @"", self).tag = 1;
    add(help, @"Role Vectors Dataset", @selector(openHelp:), @"", self).tag = 2;
    add(help, @"Gemma Scope Features on Neuronpedia", @selector(openHelp:), @"", self).tag = 3;
    NSApp.helpMenu = help;
    return bar;
}
@end

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSApplication *app = NSApplication.sharedApplication;
        AppDelegate *delegate = [AppDelegate new];
        app.delegate = delegate;
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        [app run];
    }
    return 0;
}
