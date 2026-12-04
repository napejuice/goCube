//go:build !wayland || !vulkan

package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "This program draws with Vulkan on Wayland only.")
	fmt.Fprintln(os.Stderr, "Run it with:  go run -tags wayland,vulkan .")
	os.Exit(1)
}
