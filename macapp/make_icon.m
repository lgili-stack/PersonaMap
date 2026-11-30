// App icon generator (1024×1024 PNG): a macOS-style squircle with a vertical gradient, a soft
// accent glow and an original drawing of the persona map (or a short text glyph with --text).
//
// Build: clang -fobjc-arc -framework Cocoa make_icon.m -o make_icon
// Usage: make_icon OUT.png [--text "PM"] [--top #26305a] [--bottom #0f1428] [--accent #e8553e]
//                  [--glyph #ffffff] [--scale 0.46]
#import <Cocoa/Cocoa.h>

static NSColor *hex(NSString *s, NSColor *fb) {
    unsigned v = 0;
    if ([s hasPrefix:@"#"] && s.length == 7 && [[NSScanner scannerWithString:[s substringFromIndex:1]] scanHexInt:&v])
        return [NSColor colorWithSRGBRed:((v >> 16) & 255) / 255.0 green:((v >> 8) & 255) / 255.0 blue:(v & 255) / 255.0 alpha:1];
    return fb;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: make_icon OUT.png [--text T] [--top #hex] [--bottom #hex] [--accent #hex] [--glyph #hex] [--scale f]\n"); return 1; }
        NSMutableDictionary *o = [@{@"top": @"#26305a", @"bottom": @"#0f1428", @"accent": @"#e8553e", @"glyph": @"#ffffff",
                                    @"scale": @"0.46"} mutableCopy];
        for (int i = 2; i + 1 < argc; i += 2) o[[@(argv[i]) stringByReplacingOccurrencesOfString:@"--" withString:@""]] = @(argv[i + 1]);

        NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:NULL pixelsWide:1024 pixelsHigh:1024 bitsPerSample:8
                                                                   samplesPerPixel:4 hasAlpha:YES isPlanar:NO colorSpaceName:NSCalibratedRGBColorSpace
                                                                       bytesPerRow:0 bitsPerPixel:0];
        [NSGraphicsContext saveGraphicsState];
        NSGraphicsContext.currentContext = [NSGraphicsContext graphicsContextWithBitmapImageRep:rep];

        // Apple icon grid: 824 body, ~185 corner radius, soft drop shadow
        NSRect body = NSMakeRect(100, 100, 824, 824);
        NSBezierPath *shape = [NSBezierPath bezierPathWithRoundedRect:body xRadius:185 yRadius:185];
        [NSGraphicsContext saveGraphicsState];
        NSShadow *sh = [NSShadow new];
        sh.shadowColor = [NSColor colorWithWhite:0 alpha:0.45]; sh.shadowOffset = NSMakeSize(0, -12); sh.shadowBlurRadius = 28;
        [sh set];
        [hex(o[@"bottom"], NSColor.blackColor) setFill];
        [shape fill];
        [NSGraphicsContext restoreGraphicsState];

        [NSGraphicsContext saveGraphicsState];
        [shape addClip];
        [[[NSGradient alloc] initWithStartingColor:hex(o[@"top"], NSColor.darkGrayColor) endingColor:hex(o[@"bottom"], NSColor.blackColor)]
            drawInRect:body angle:-90];
        NSColor *accent = hex(o[@"accent"], nil);
        if (accent) {  // glow from the lower left
            NSGradient *glow = [[NSGradient alloc] initWithStartingColor:[accent colorWithAlphaComponent:0.55]
                                                             endingColor:[accent colorWithAlphaComponent:0]];
            [glow drawFromCenter:NSMakePoint(260, 250) radius:0 toCenter:NSMakePoint(260, 250) radius:560 options:0];
        }
        [[[NSGradient alloc] initWithStartingColor:[NSColor colorWithWhite:1 alpha:0.10] endingColor:[NSColor colorWithWhite:1 alpha:0]]
            drawInRect:NSMakeRect(100, 600, 824, 324) angle:-90];  // top sheen

        NSColor *glyph = hex(o[@"glyph"], NSColor.whiteColor);
        double scale = [o[@"scale"] doubleValue] ?: 0.46;
        NSShadow *gs = [NSShadow new];
        gs.shadowColor = [NSColor colorWithWhite:0 alpha:0.35]; gs.shadowOffset = NSMakeSize(0, -8); gs.shadowBlurRadius = 18;
        [gs set];
        if (o[@"text"]) {
            NSString *t = o[@"text"];
            NSFont *f = [NSFont systemFontOfSize:824 * scale * (t.length > 1 ? 0.8 : 1.1) weight:NSFontWeightHeavy];
            NSDictionary *at = @{NSFontAttributeName: f, NSForegroundColorAttributeName: glyph, NSKernAttributeName: @(-12)};
            NSSize sz = [t sizeWithAttributes:at];
            [t drawAtPoint:NSMakePoint(512 - sz.width / 2, 512 - sz.height / 2 + f.descender / 2) withAttributes:at];
        } else {
            // Original drawing (Apple's licence forbids SF Symbols in app icons): the map itself, a
            // wireframe cube of persona space with role dots and one conversation's amber path.
            NSColor *acc = hex(o[@"accent"], NSColor.orangeColor);
            NSPoint f0 = {286, 262}, d = {150, 120};  // front face corner, depth offset
            double w = 380;
            NSPoint F[4] = {{f0.x, f0.y}, {f0.x + w, f0.y}, {f0.x + w, f0.y + w}, {f0.x, f0.y + w}};
            NSPoint B[4]; for (int i = 0; i < 4; i++) B[i] = NSMakePoint(F[i].x + d.x, F[i].y + d.y);
            NSBezierPath *back = [NSBezierPath bezierPath];  // hidden edges, dashed
            back.lineWidth = 7; CGFloat dash[2] = {22, 18}; [back setLineDash:dash count:2 phase:0];
            [back moveToPoint:B[0]]; [back lineToPoint:B[1]]; [back moveToPoint:B[0]]; [back lineToPoint:B[3]];
            [back moveToPoint:B[0]]; [back lineToPoint:F[0]];
            [[glyph colorWithAlphaComponent:0.22] setStroke]; [back stroke];
            NSBezierPath *edges = [NSBezierPath bezierPath];
            edges.lineWidth = 9; edges.lineJoinStyle = NSLineJoinStyleRound;
            [edges moveToPoint:F[0]]; for (int i = 1; i < 4; i++) [edges lineToPoint:F[i]]; [edges closePath];
            [edges moveToPoint:F[1]]; [edges lineToPoint:B[1]]; [edges lineToPoint:B[2]]; [edges lineToPoint:B[3]]; [edges lineToPoint:F[3]];
            [edges moveToPoint:F[2]]; [edges lineToPoint:B[2]];
            [[glyph colorWithAlphaComponent:0.5] setStroke]; [edges stroke];
            unsigned seed = 7;  // fixed seed: the same dots every build
            for (int i = 0; i < 34; i++) {
                seed = seed * 1103515245u + 12345u; double u = (seed >> 8 & 0xffff) / 65535.0;
                seed = seed * 1103515245u + 12345u; double v = (seed >> 8 & 0xffff) / 65535.0;
                seed = seed * 1103515245u + 12345u; double t = (seed >> 8 & 0xffff) / 65535.0;
                NSPoint c = NSMakePoint(f0.x + 40 + u * (w - 80) + t * d.x, f0.y + 40 + v * (w - 80) + t * d.y);
                double r = 9 + 9 * t;
                [[glyph colorWithAlphaComponent:0.25 + 0.4 * t] setFill];
                [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(c.x - r, c.y - r, 2 * r, 2 * r)] fill];
            }
            NSPoint s0 = {700, 560}, s1 = {430, 330};  // from the Assistant corner, drifting away
            NSBezierPath *path = [NSBezierPath bezierPath];
            path.lineWidth = 20; path.lineCapStyle = NSLineCapStyleRound;
            [path moveToPoint:s0];
            [path curveToPoint:s1 controlPoint1:NSMakePoint(640, 360) controlPoint2:NSMakePoint(560, 470)];
            [acc setStroke]; [path stroke];
            [glyph setFill];
            [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(s0.x - 22, s0.y - 22, 44, 44)] fill];
            NSGradient *halo = [[NSGradient alloc] initWithStartingColor:[acc colorWithAlphaComponent:0.6] endingColor:[acc colorWithAlphaComponent:0]];
            [halo drawFromCenter:s1 radius:0 toCenter:s1 radius:110 options:0];
            [acc setFill];
            [[NSBezierPath bezierPathWithOvalInRect:NSMakeRect(s1.x - 40, s1.y - 40, 80, 80)] fill];
        }
        [NSGraphicsContext restoreGraphicsState];

        [[NSColor colorWithWhite:1 alpha:0.10] setStroke];
        shape.lineWidth = 2;
        [shape stroke];
        [NSGraphicsContext restoreGraphicsState];

        NSData *png = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        return [png writeToFile:@(argv[1]) atomically:YES] ? 0 : 1;
    }
}
